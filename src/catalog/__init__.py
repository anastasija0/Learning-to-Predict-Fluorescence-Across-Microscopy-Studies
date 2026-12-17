"""The dataset catalog shared by scraping and training.

    db.py       connect to data/lmc.db (SQLite), creating its tables and views from schema.sql
    schema.sql  tables (sources, studies, acquisition_sets, files, file_meta, ...) and views
    naming.py   parse archive paths (Study_N/image_X_BF_z3.ome.tiff) into study, image, role, modality, z

Create the database:  python3 -m catalog.db
"""
