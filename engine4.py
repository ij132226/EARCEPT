import numpy as np, sounddevice as sd, threading, time
from scipy.signal import butter, sosfilt

FS, BLOCK, TAPS = 48000, 480, 1024     # 480 = 10 ms, matches Windows shared-mode period
NFFT = 2048                            # must be >= BLOCK + TAPS - 1

# ================= CONFIG (yahin badlo) =================
USE_XMOS   = True                       # True = XMOS 8ch, False = Realtek stereo
IN_NAMES   = ["CABLE Output"]           # system audio yahan se aata hai
REALTEK_NAMES = ["Speaker/Headphone", "Headphones (Realtek", "Speakers (Realtek"]
XMOS_NAMES = ["XMOS", "xCORE", "USB Audio"]   # kal device list dekh ke sahi naam daalo
LAYOUT_FILE = "speakers.json"
OUT_API_PREF = ["WDM-KS", "WASAPI", "DirectSound", "MME"]   # tone8_xmos WDM-KS par chala tha; WASAPI par output atakta hai
SPATIAL_MIX = 0.7    # 0 = purana (cup ke chaaron driver barabar), 1 = disha ke hisaab se drivers; HRTF ka asar badhane ke liye
# =========================================================

def find_wasapi(name_parts, want_input):
    wasapi = [i for i, h in enumerate(sd.query_hostapis()) if h["name"] == "Windows WASAPI"][0]
    key = "max_input_channels" if want_input else "max_output_channels"
    avail = [(i, d["name"]) for i, d in enumerate(sd.query_devices())
             if d["hostapi"] == wasapi and d[key] > 0]
    for part in name_parts:                       # pehle naam ko priority, phir agla
        for i, n in avail:
            if part.lower() in n.lower():
                return i
    raise SystemExit(f"WASAPI device not found: {name_parts}\nAvailable:\n" +
                     "\n".join(f"{i}: {n}" for i, n in avail))

def find_multich_out(name_parts, min_ch):
    """XMOS 8ch: WASAPI shows only the 2ch mix format, so fall back to WDM-KS/DirectSound/MME."""
    apis = sd.query_hostapis(); devs = sd.query_devices()
    for pref in OUT_API_PREF:
        for i, d in enumerate(devs):
            api = apis[d["hostapi"]]["name"]
            if pref in api and d["max_output_channels"] >= min_ch and \
               any(p.lower() in d["name"].lower() for p in name_parts):
                return i, api
    raise SystemExit(f"No output device with >= {min_ch} ch matching {name_parts}\n" +
                     "\n".join(f"{i}: {d['name']} [{apis[d['hostapi']]['name']}] {d['max_output_channels']}ch"
                                for i, d in enumerate(devs) if d["max_output_channels"] >= 2))

IN_DEV = find_wasapi(IN_NAMES, True)
if USE_XMOS:
    from speaker_layout import Layout
    LAYOUT = Layout(LAYOUT_FILE)
    OUT_CH = LAYOUT.n_out
    OUT_DEV, OUT_API = find_multich_out(XMOS_NAMES, OUT_CH)
else:
    OUT_DEV = find_wasapi(REALTEK_NAMES, False)
    OUT_CH = 2
    OUT_API = "Windows WASAPI"
_d = sd.query_devices()
print("IN_DEV", IN_DEV, "=", _d[IN_DEV]["name"], f"({_d[IN_DEV]['max_input_channels']}in)")
print("OUT_DEV", OUT_DEV, "=", _d[OUT_DEV]["name"], f"[{OUT_API}]", "OUT_CH", OUT_CH)
SWAP_LR = True
MASTER = 1.0
BASS_XOVER = 220
DRY = 0.2

d = np.load("hrtf_1024_df.npz")
IR, POS = d["ir"], d["pos"]
H = np.fft.rfft(IR, NFFT, axis=-1)

def vec(az, el):
    az, el = np.radians(az), np.radians(el)
    return np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
HV = np.stack([vec(a, e) for a, e, _ in POS])

def spectrum_for(az, el=0.0):
    dots = HV @ vec(az, el)
    idx = np.argsort(-dots)[:3]
    ang = np.degrees(np.arccos(np.clip(dots[idx], -1, 1)))
    w = 1.0 / (ang + 1.0) ** 2
    w /= w.sum()
    return np.tensordot(w, H[idx], axes=(0, 0))

# Linkwitz-Riley 4th order crossover
_lp = butter(2, BASS_XOVER, "low", fs=FS, output="sos")
_hp = butter(2, BASS_XOVER, "high", fs=FS, output="sos")
SOS_LP, SOS_HP = np.vstack([_lp, _lp]), np.vstack([_hp, _hp])
zi_lp = np.zeros((SOS_LP.shape[0], 2, 2))
zi_hp = np.zeros((SOS_HP.shape[0], 2, 2))

def high_shelf_sos(fc, gain_db, fs, S=0.7):
    A = 10 ** (gain_db / 40); w = 2 * np.pi * fc / fs
    cw, sw = np.cos(w), np.sin(w)
    al = sw / 2 * np.sqrt((A + 1 / A) * (1 / S - 1) + 2)
    sA = 2 * np.sqrt(A) * al
    b0 = A * ((A + 1) + (A - 1) * cw + sA)
    b1 = -2 * A * ((A - 1) + (A + 1) * cw)
    b2 = A * ((A + 1) + (A - 1) * cw - sA)
    a0 = (A + 1) - (A - 1) * cw + sA
    a1 = 2 * ((A - 1) - (A + 1) * cw)
    a2 = (A + 1) - (A - 1) * cw - sA
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1, a1 / a0, a2 / a0]])

SHELF_DB, SHELF_HZ = -3.0, 5000
SOS_SH = high_shelf_sos(SHELF_HZ, SHELF_DB, FS)
zi_sh = np.zeros((1, 2, OUT_CH if USE_XMOS else 2))      # sosfilt(axis=0): (sections, 2, channels)

K_AMB = 0.5
SOURCES = [dict(az=+30.0, ch=0), dict(az=-30.0, ch=1),
           dict(az=+110.0, ch=2), dict(az=-110.0, ch=3)]
head_yaw = 0.0
ORBIT = 0.0        # deg/s: scene khud ghoomta hai (test ke liye)
hist = np.zeros((NFFT, 4), np.float32)
prev = [None, None, None, None]
fade = np.linspace(0, 1, BLOCK, dtype=np.float32)[:, None]

LIM_T, lim_g = 0.9, 1.0

def limiter(x):
    global lim_g
    pk = float(np.abs(x).max())
    tgt = min(1.0, LIM_T / pk) if pk > 0 else 1.0
    g_new = tgt if tgt < lim_g else min(1.0, lim_g + 0.01)
    ramp = np.linspace(lim_g, g_new, len(x), dtype=np.float32)[:, None]
    lim_g = g_new
    return x * ramp

def render_sources(block):
    """Har virtual source ka HRTF-filtered binaural (BLOCK,2) alag-alag: [(az_head_frame, y), ...]"""
    global hist
    hist = np.concatenate([hist[BLOCK:], block])
    res = []
    yaw = head_yaw
    for k, s in enumerate(SOURCES):
        X = np.fft.rfft(hist[:, s["ch"]])
        az = s["az"] - yaw
        if prev[k] is not None and prev[k][0] == az:
            res.append((az, np.fft.irfft(X * prev[k][1], NFFT, axis=-1)[:, -BLOCK:].T))
            continue
        Hn = spectrum_for(az)
        y_new = np.fft.irfft(X * Hn, NFFT, axis=-1)[:, -BLOCK:].T
        if prev[k] is None:
            y = y_new
        else:
            y_old = np.fft.irfft(X * prev[k][1], NFFT, axis=-1)[:, -BLOCK:].T
            y = (1 - fade) * y_old + fade * y_new
        prev[k] = (az, Hn)
        res.append((az, y))
    return res

def render(block):                       # Realtek / 2ch: purana summed binaural
    out = np.zeros((BLOCK, 2), np.float32)
    for az, y in render_sources(block):
        out += y
    return out

def render_drivers(block):               # XMOS: har source ko uski disha ke drivers par
    D = np.zeros((BLOCK, OUT_CH), np.float32)
    for az, y in render_sources(block):
        w = LAYOUT.weights_for(az, 0.0, SPATIAL_MIX)
        for i in range(len(w)):
            D[:, LAYOUT.ch[i]] += y[:, LAYOUT.src_ear[i]] * w[i]
    return D

def to_output(ear):
    if USE_XMOS:
        return LAYOUT.fan_out(ear)       # speakers.json se: gain, polarity, swap_lr, channel map
    return ear[:, ::-1] if SWAP_LR else ear

# ---------- buffering (drift-compensated ring) ----------
RING = 1 << 15
TARGET = 6144                  # ~128 ms cushion: WDM-KS XMOS ~4096-frame bursts mein callback bulata hai (~12 underruns/s) -> cushion burst se bada hona chahiye
ring = np.zeros((RING, 2), np.float32)
wpos, rpos, primed = 0, 0.0, False
stats = dict(underruns=0, drops=0, in_status=0, out_status=0, peak=0.0, ms=0.0, fill=0)

def in_cb(indata, frames, t, status):
    global wpos
    if status: stats["in_status"] += 1
    n = len(indata)
    ring[(wpos + np.arange(n)) % RING] = indata
    wpos += n

def out_cb(outdata, frames, t, status):
    global zi_lp, zi_hp, zi_sh, primed, rpos, head_yaw
    if ORBIT: head_yaw = (head_yaw + ORBIT * BLOCK / FS) % 360.0
    if status: stats["out_status"] += 1
    fill = wpos - rpos
    if not primed:
        if fill < TARGET:
            outdata.fill(0); return
        rpos = wpos - TARGET; primed = True; fill = TARGET
    if fill > RING // 2:                       # way too far behind: resync
        rpos = wpos - TARGET; fill = TARGET; stats["drops"] += 1
    if fill < BLOCK + 2:                       # ran dry: re-prime
        stats["underruns"] += 1; primed = False
        outdata.fill(0); return
    t0 = time.perf_counter()

    # tiny speed correction keeps fill near TARGET
    ratio = 1.0 + float(np.clip((fill - TARGET) * 2e-7, -5e-4, 5e-4))
    pos = rpos + np.arange(BLOCK) * ratio
    i0 = np.floor(pos).astype(np.int64)
    fr = (pos - i0).astype(np.float32)[:, None]
    blk = ring[i0 % RING] * (1 - fr) + ring[(i0 + 1) % RING] * fr
    rpos += BLOCK * ratio
    stats["fill"] = int(fill)

    low, zi_lp = sosfilt(SOS_LP, blk, axis=0, zi=zi_lp)
    high, zi_hp = sosfilt(SOS_HP, blk, axis=0, zi=zi_hp)
    high = high.astype(np.float32)
    M = (high[:, 0] + high[:, 1]) / 2
    S = (high[:, 0] - high[:, 1]) / 2
    chans = np.stack([M + (1 - K_AMB) * S, M - (1 - K_AMB) * S,
                      K_AMB * S, -K_AMB * S], axis=1).astype(np.float32)
    if USE_XMOS:
        other = low.mean(axis=1, keepdims=True).astype(np.float32)          # bass: dono kaan barabar
        if DRY: other = other + DRY * high
        tot = render_drivers(chans) + LAYOUT.fan_out(other)
        tot, zi_sh = sosfilt(SOS_SH, tot, axis=0, zi=zi_sh)
        tot = tot.astype(np.float32)
        stats["peak"] = max(stats["peak"], float(np.abs(tot).max()))
        outdata[:] = np.tanh(limiter(tot * MASTER))
    else:
        ear = render(chans)
        ear += low.mean(axis=1, keepdims=True).astype(np.float32)
        if DRY: ear += DRY * high
        ear, zi_sh = sosfilt(SOS_SH, ear, axis=0, zi=zi_sh)
        ear = ear.astype(np.float32)
        stats["peak"] = max(stats["peak"], float(np.abs(ear).max()))
        outdata[:] = np.tanh(limiter(to_output(ear) * MASTER))
    stats["ms"] = max(stats["ms"], (time.perf_counter() - t0) * 1000)

def report():
    while True:
        time.sleep(3)
        print(f"[stats] underruns={stats['underruns']} drops={stats['drops']} "
              f"in_flags={stats['in_status']} out_flags={stats['out_status']} "
              f"fill={stats['fill']} peak={stats['peak']:.2f} "
              f"render_ms={stats['ms']:.1f} (budget {BLOCK/FS*1000:.1f})")
        stats["peak"] = 0.0; stats["ms"] = 0.0

def keys():
    global head_yaw, SPATIAL_MIX, ORBIT
    print("Commands: <angle>=yaw | m <0..1>=directional mix | o <deg/s>=scene ghumao (o 0 = ruko)")
    while True:
        c = input("> ").strip().lower()
        try:
            if c.startswith("m"): SPATIAL_MIX = min(1.0, max(0.0, float(c[1:]))); print("SPATIAL_MIX:", SPATIAL_MIX)
            elif c.startswith("o"): ORBIT = float(c[1:]); print("ORBIT deg/s:", ORBIT)
            else: head_yaw = float(c); print("yaw:", head_yaw)
        except ValueError: pass

threading.Thread(target=keys, daemon=True).start()
threading.Thread(target=report, daemon=True).start()
ws_in = sd.WasapiSettings(exclusive=False)
ws_out = sd.WasapiSettings(exclusive=False) if "WASAPI" in OUT_API else None   # shared: Windows mixer must be 8ch (7.1) 48k
with sd.InputStream(device=IN_DEV, samplerate=FS, blocksize=BLOCK, channels=2,
                    dtype="float32", latency="high", callback=in_cb, extra_settings=ws_in), \
     sd.OutputStream(device=OUT_DEV, samplerate=FS, blocksize=BLOCK, channels=OUT_CH,
                     dtype="float32", latency="high", callback=out_cb, extra_settings=ws_out):
    print("Running. Commands upar dekho. Ctrl+C to stop.")
    sd.sleep(10**9)
