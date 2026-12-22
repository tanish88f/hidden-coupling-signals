"""Download the public data for the tail-state test: Kenneth French's industry returns, and FRED yields and the VIX."""
import io
import pathlib
import urllib.request
import zipfile

HERE = pathlib.Path(__file__).parent / "public"
FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/30_Industry_Portfolios_daily_CSV.zip"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?cosd=1986-01-01&id="


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as r:
        return r.read()


if __name__ == "__main__":
    HERE.mkdir(exist_ok=True)
    archive = zipfile.ZipFile(io.BytesIO(get(FRENCH)))
    (HERE / "industries.csv").write_bytes(archive.read(archive.namelist()[0]))
    for name in ("DGS10", "DGS1", "DAAA", "DBAA", "VIXCLS"):
        (HERE / f"{name}.csv").write_bytes(get(FRED + name))
    print("saved to", HERE)
