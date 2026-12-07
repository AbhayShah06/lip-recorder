import pickle
from common import wer_counts
rows = pickle.load(open("exp_snap2.pkl", "rb"))
def wer(h): 
    e = sum(wer_counts(r["ref"], x)[0] for r, x in zip(rows, h)); n = sum(wer_counts(r["ref"], "")[1] for r in rows); return 100 * e / n
print("n", len(rows), "free-only WER %.1f" % wer([r["free"] for r in rows]))
for mg in [-9, 0, 0.5, 1, 1.5, 2, 3, 4, 6]:
    for minw in [0, 3]:
        def pick(r, reg):
            c = r[reg]; return c[1] if (c[0] <= r["nf"] + mg and r["nfw"] >= minw and c[1] != r["free"]) else r["free"]
        print(f"margin {mg:4} minfreewords {minw}: A(new phrases) {wer([pick(r,'A') for r in rows]):5.1f} | B(known phrases) {wer([pick(r,'B') for r in rows]):5.1f}")
