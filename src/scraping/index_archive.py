from catalog.db import connect
from scraping.archive.index import index


def main():
    con = connect()
    print(f"{index(con)} new files")
    for row in con.execute("SELECT role, count(*) AS n FROM files GROUP BY role"):
        print(f"  {row['role']:7} {row['n']}")
    studies = con.execute("SELECT count(*) FROM studies").fetchone()[0]
    fovs = con.execute("SELECT count(*) FROM acquisition_sets").fetchone()[0]
    print(f"{studies} studies, {fovs} fields of view")


if __name__ == "__main__":
    main()
