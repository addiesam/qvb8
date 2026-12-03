"""The Triton kernel of kv/fused_attn.py: attention over qvb8 KV ids, split over keys."""
import triton
import triton.language as tl



@triton.jit
def _fwd_split(Q, KI, VI, KC, VC, KMIN, KSTEP, VMIN, VSTEP,
               T_START, T_LEN, T_SEG, HK, HV, T_HK, T_HV,
               O, M_OUT, L_OUT,
               q_pos0, n_tiles, tiles_per_split, scale, n_rows,
               stride_ki_n, stride_ki_h, stride_qr, stride_qh,
               G: tl.constexpr, BLOCK_M: tl.constexpr,
               D: tl.constexpr, BLOCK_N: tl.constexpr, NHKV: tl.constexpr, WIDE: tl.constexpr,
               HAS_HI: tl.constexpr):
    # grid (kv head, split, query-row block). Query rows of one kv head are
    # r = i * G + g (token i, group member g); a block holds BLOCK_M of them,
    # so any query length works -- decode, verify AND prefill chunks. The
    # per-segment affine is applied to q on the fly (no per-segment q copy).
    h = tl.program_id(0)
    sp = tl.program_id(1)
    rb = tl.program_id(2)
    rows = rb * BLOCK_M + tl.arange(0, BLOCK_M)
    qi = rows // G
    qg = rows % G
    row_ok = rows < n_rows
    d = tl.arange(0, D)
    qpos = q_pos0 + qi
    qmax = q_pos0 + (tl.minimum(rb * BLOCK_M + BLOCK_M, n_rows) - 1) // G

    q = tl.load(Q + qi[:, None] * stride_qr + (h * G + qg)[:, None] * stride_qh + d[None, :],
                mask=row_ok[:, None], other=0.0)                      # model dtype

    qf = q.to(tl.float32)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    prev = -1
    vmin = tl.zeros([D], tl.float32)
    vstep = tl.zeros([D], tl.float32)
    vc = 0.0
    qs_hi = tl.zeros([BLOCK_M, D], tl.float16)
    qs_lo = tl.zeros([BLOCK_M, D], tl.float16)
    qb = tl.zeros([BLOCK_M], tl.float32)

    t0 = sp * tiles_per_split
    t1 = tl.minimum(t0 + tiles_per_split, n_tiles)
    for t in range(t0, t1):
        start = tl.load(T_START + t)
        if start <= qmax:                                   # causal: tile visible at all
            nlen = tl.load(T_LEN + t)
            seg = tl.load(T_SEG + t)
            if seg != prev:                              # new segment: rescale q once
                pidx = (seg * NHKV + h) * D + d
                kstep = tl.load(KSTEP + pidx)
                kmid = tl.load(KMIN + pidx)
                kc = tl.load(KC + seg * NHKV + h)
                vmin = tl.load(VMIN + pidx)
                vstep = tl.load(VSTEP + pidx)
                vc = tl.load(VC + seg * NHKV + h)
                # K = kmid + kstep * (id - kc): q.k = (q*kstep).id + q.kmid - kc*sum(q*kstep)
                qs32 = qf * kstep[None, :]
                qs_hi = qs32.to(tl.float16)
                qs_lo = (qs32 - qs_hi.to(tl.float32)).to(tl.float16)   # hi + lo ~ fp32
                qb = tl.sum(qf * kmid[None, :], axis=1) - kc * tl.sum(qs32, axis=1)
                prev = seg

            n = tl.arange(0, BLOCK_N)
            n_ok = n < nlen
            kp = KI + (start + n)[:, None] * stride_ki_n + h * stride_ki_h + d[None, :]
            if WIDE:
                # 9..16-bit ids (int16 holding the uint16 bit pattern): id = hi * 256 + lo, both bytes exact in fp16
                kr = tl.load(kp, mask=n_ok[:, None], other=0).to(tl.int32) & 0xFFFF
                klt = tl.trans((kr & 255).to(tl.float16))
                kht = tl.trans((kr >> 8).to(tl.float16))
                s = (tl.dot(qs_hi, klt, out_dtype=tl.float32) + tl.dot(qs_lo, klt, out_dtype=tl.float32)
                     + 256.0 * (tl.dot(qs_hi, kht, out_dtype=tl.float32) + tl.dot(qs_lo, kht, out_dtype=tl.float32)))
            else:
                k = tl.load(kp, mask=n_ok[:, None], other=0).to(tl.float16)   # raw ids
                kt = tl.trans(k)
                s = tl.dot(qs_hi, kt, out_dtype=tl.float32) + tl.dot(qs_lo, kt, out_dtype=tl.float32)
            if HAS_HI:
                # high-byte pool: a (segment, head) with 9..16-bit ids keeps its low byte in KI and its high byte in
                # HK rows (row of this tile's first key, -1 = none): id = hi * 256 + lo, both exact in fp16
                hk_row = tl.load(T_HK + t * NHKV + h)
                if hk_row >= 0:
                    khi = tl.load(HK + (hk_row + n)[:, None] * D + d[None, :], mask=n_ok[:, None], other=0)
                    khit = tl.trans(khi.to(tl.float16))
                    s += 256.0 * (tl.dot(qs_hi, khit, out_dtype=tl.float32) + tl.dot(qs_lo, khit, out_dtype=tl.float32))
            s = (s + qb[:, None]) * scale
            kpos = start + n
            ok = n_ok[None, :] & (kpos[None, :] <= qpos[:, None]) & row_ok[:, None]
            s = tl.where(ok, s, float("-inf"))

            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp(m_i - m_safe)
            p = tl.exp(s - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)

            vp = VI + (start + n)[:, None] * stride_ki_n + h * stride_ki_h + d[None, :]
            # V = vmid + vstep * (id - vc): centre on the accumulator side. Both terms use
            # the SAME fp16-rounded p, so its rounding cancels instead of being amplified.
            p16 = p.to(tl.float16)
            if WIDE:
                vr = tl.load(vp, mask=n_ok[:, None], other=0).to(tl.int32) & 0xFFFF
                pv = (tl.dot(p16, (vr & 255).to(tl.float16), out_dtype=tl.float32)
                      + 256.0 * tl.dot(p16, (vr >> 8).to(tl.float16), out_dtype=tl.float32))
            else:
                v = tl.load(vp, mask=n_ok[:, None], other=0).to(tl.float16)
                pv = tl.dot(p16, v, out_dtype=tl.float32)
            if HAS_HI:
                hv_row = tl.load(T_HV + t * NHKV + h)
                if hv_row >= 0:
                    vhi = tl.load(HV + (hv_row + n)[:, None] * D + d[None, :], mask=n_ok[:, None], other=0)
                    pv += 256.0 * tl.dot(p16, vhi.to(tl.float16), out_dtype=tl.float32)
            ps = tl.sum(p16.to(tl.float32), axis=1)
            acc = acc * alpha[:, None] + (pv - vc * ps[:, None]) * vstep[None, :] + ps[:, None] * vmin[None, :]
            m_i = m_new

    base = (sp * NHKV + h) * n_rows
    o_ptr = O + (base + rows)[:, None] * D + d[None, :]
    tl.store(o_ptr, acc, mask=row_ok[:, None])
    tl.store(M_OUT + base + rows, m_i, mask=row_ok)
    tl.store(L_OUT + base + rows, l_i, mask=row_ok)


fwd_split = _fwd_split                                   # the name of the kernel table (Backend.named_kernels)
