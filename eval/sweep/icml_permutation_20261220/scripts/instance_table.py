"""Generate the per-instance appendix table directly from the released rows."""
from pathlib import Path
import argparse
import csv

def read(d, name):
    with (d/name).open(newline='') as f:
        return list(csv.DictReader(f))

def fmt(val,digits=3):
    if val == "":
        return "---"
    num=float(val)
    return "$"+format(num, f".{digits}f")+"$"

def main(d):
    cases = [row for row in read(d,"instances.csv") if row["h"]!="25" and row["start_index"]=="0"]
    values = {(row["task"], row["h"], row["polytope_index"]):row for row in read(d,"per_instance.csv")
              if row["h"]!="25" and int(row["queries"])==(500 if row["task"]=="mori" else 1000)}
    assert len(values)==120 and len(cases)==45
    lines=[]
    prev=None
    for row in cases:
        h,p=row["h"],row["polytope_index"]
        if h!=prev and prev is not None:
            lines.append(r"\midrule")
        prev=h
        v=values["volume",h,p]
        a=values["axion",h,p]
        m=values.get(("mori",h,p))
        _, file, index = row["source_id"].split(":")
        assert file==f"polytopes-4d-{row['vertices']}-vertices.parquet"
        cols=[h,p,row["vertices"],index,row["mutable_faces"],row["sampled_faces"],
              fmt(v["gain_over_random_pool"]),fmt(a["gain_over_random_pool"]),
              fmt(m["gain_over_random_pool"],1) if m else "---",
              fmt(v["gain_over_uniform"]),fmt(v["aligned_minus_permuted"])]
        lines.append(" & ".join(cols)+r" \\")
    # Close the final row in main_new.tex so that \bottomrule follows \\ directly.
    lines[-1] = lines[-1].removesuffix(r" \\")
    (d/"instance_rows.tex").write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("supplement",type=Path)
    main(parser.parse_args().supplement)
