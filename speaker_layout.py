"""speakers.json ko padhta hai. Engine isse import karega.
Chalane par layout ka table print karta hai aur check karta hai ki config sahi hai."""
import json, numpy as np

def vec(az, el):
    az, el = np.radians(az), np.radians(el)
    return np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])

class Layout:
    def __init__(self, path="speakers.json"):
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        self.fs = cfg.get("fs", 48000)
        self.swap_lr = cfg.get("swap_lr", False)
        # "enabled": false wale speakers skip hote hain (jaise kharab ya abhi nahi lage)
        self.sp = [s for s in cfg["speakers"] if s.get("enabled", True)]
        if not self.sp:
            raise ValueError("Koi speaker enabled nahi hai")
        # XMOS device ke kitne channel kholne hain: JSON mein "n_out" do (jaise 8), warna max ch
        self.n_out = int(cfg.get("n_out", max(s["ch"] for s in self.sp)))
        self.validate()
        self.vecs = np.stack([vec(s["az"], s["el"]) for s in self.sp])   # (N,3)
        self.gain = np.array([10 ** (s.get("gain_db", 0) / 20) * s.get("polarity", 1) for s in self.sp])
        self.delay = np.array([round(s.get("delay_ms", 0) * self.fs / 1000) for s in self.sp], int)
        self.ch = np.array([s["ch"] - 1 for s in self.sp], int)          # 0-based output index
        self.ear = np.array([0 if s["ear"] == "L" else 1 for s in self.sp], int)

    def validate(self):
        chs = [s["ch"] for s in self.sp]
        if len(set(chs)) != len(chs):
            raise ValueError("Ek hi channel number do speakers par hai: %s" % chs)
        for s in self.sp:
            if s["ear"] not in ("L", "R"):
                raise ValueError("%s: ear 'L' ya 'R' hona chahiye" % s["name"])
            if not (-90 <= s["el"] <= 90):
                raise ValueError("%s: el -90 se 90 ke beech" % s["name"])

    def panning_gains(self, az, el=0.0, sharp=2.0):
        """Kisi bhi virtual direction ke liye 8 driver gains (cosine panning, power-normalised).
        Option B (driver-aware rendering) ke liye baad mein kaam aayega."""
        g = np.clip(self.vecs @ vec(az, el), 0, None) ** sharp
        return g / (np.linalg.norm(g) + 1e-9)

    @property
    def src_ear(self):
        """Har driver kis ear-signal column ko bajata hai (swap_lr ke saath)."""
        return (1 - self.ear) if self.swap_lr else self.ear

    def weights_for(self, az, el=0.0, mix=0.7, sharp=2.0):
        """Ek virtual source (head frame mein az/el) ke liye har driver ka weight (len = enabled speakers).
        mix=0: purana tareeka (cup ke chaaron driver barabar). mix=1: source ki disha ke sabse paas ke drivers
        zyada bajte hain (aage ka source -> front driver, peeche ka -> back driver, upar ka -> up driver).
        Har cup ka total power constant rehta hai; gain/polarity shamil hai."""
        g = ((self.vecs @ vec(az, el) + 1.0) / 2.0) ** sharp          # (N,) 0..1, hamesha > 0
        w = np.zeros(len(self.sp))
        for e in (0, 1):
            idx = np.where(self.ear == e)[0]
            if len(idx) == 0: continue
            uni = np.full(len(idx), 1.0 / np.sqrt(len(idx)))
            dr = g[idx] / (np.linalg.norm(g[idx]) + 1e-9)
            b = (1 - mix) * uni + mix * dr
            w[idx] = b / (np.linalg.norm(b) + 1e-9)                   # power constant
        return w * self.gain

    def fan_out(self, ear_block):
        """ear_block: (BLOCK,2) binaural L/R -> (BLOCK, n_out). Har cup ke drivers ko apne kaan ka signal,
        gain aur polarity ke saath. Cup ke drivers ka total power barabar rakha gaya hai."""
        if self.swap_lr:
            ear_block = ear_block[:, ::-1]
        out = np.zeros((ear_block.shape[0], self.n_out), np.float32)
        for e in (0, 1):
            idx = np.where(self.ear == e)[0]
            if len(idx) == 0: continue
            norm = 1.0 / np.sqrt(len(idx))
            for i in idx:
                out[:, self.ch[i]] = ear_block[:, e] * self.gain[i] * norm
        return out

if __name__ == "__main__":
    L = Layout()
    print(f"{'ch':>2} {'name':14} {'ear':3} {'az':>5} {'el':>4} {'gain_dB':>7} {'delay':>6} {'pol':>3}")
    for s in sorted(L.sp, key=lambda s: s["ch"]):
        print(f"{s['ch']:>2} {s['name']:14} {s['ear']:3} {s['az']:>5} {s['el']:>4} "
              f"{s.get('gain_db',0):>7} {s.get('delay_ms',0):>6} {s.get('polarity',1):>3}")
    print("\nOutput channels needed:", L.n_out)
    for az in (0, 90, 180, 270):
        print(f"az {az:3d} el 0 panning gains:", np.round(L.panning_gains(az), 2))
