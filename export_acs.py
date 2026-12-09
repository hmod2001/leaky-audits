"""Run once on a machine that can reach census.gov (laptop or Colab).

Downloads ACS 1-Year person PUMS for CA and TX, 2014-2018, applies the
folktables ACSIncome and ACSEmployment filters, and writes one small file per
task with ID columns kept (SERIALNO = household, SPORDER = person in household).

    pip install folktables==0.0.12 pandas
    python export_acs.py            # writes acs_income.csv.gz, acs_employment.csv.gz

Upload the two .csv.gz files. Raw downloads (~1 GB) stay in ./acs_raw.
"""
import pandas as pd
from folktables import ACSDataSource, ACSIncome, ACSEmployment

STATES, YEARS = ["CA", "TX"], range(2014, 2019)
KEEP_IDS = ["SERIALNO", "SPORDER", "ST", "PWGTP"]

def export(problem, name):
    frames = []
    for year in YEARS:
        raw = ACSDataSource(survey_year=str(year), horizon="1-Year", survey="person",
                            root_dir="acs_raw").get_data(states=STATES, download=True)
        df = problem._preprocess(raw)                      # same filter as df_to_numpy
        X = pd.DataFrame(problem._postprocess(df[problem.features].to_numpy()),
                         columns=problem.features, index=df.index)
        y = df[problem.target] if problem.target_transform is None else problem.target_transform(df[problem.target])
        out = df[[c for c in KEEP_IDS if c in df]].copy().join(X)
        out["SERIALNO"] = out["SERIALNO"].astype(str)
        out["y"] = y.astype(int).to_numpy()
        out["year"] = year
        frames.append(out.reset_index(drop=True))
        print(name, year, len(out), flush=True)
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(f"{name}.csv.gz", index=False)
    print("wrote", f"{name}.csv.gz", data.shape, data.groupby("year").y.mean().round(3).to_dict())

if __name__ == "__main__":
    export(ACSIncome, "acs_income")
    export(ACSEmployment, "acs_employment")
