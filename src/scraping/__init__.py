"""Download the Light My Cells data, extract metadata and statistics, and fill the catalog (data/lmc.db).

    index_archive.py  list every file of the BioImage Archive study (S-BIAD1047) in the catalog
    fetch.py          download / extract / upload the listed files (python3 -m scraping.fetch --help)
    fetch_lmc2.py     Light My Cells 2: download the Seafile zips, unzip them and fill the catalog
    archive/          BioImage Archive: listing, indexing, downloads
    lmc2/             Light My Cells 2: Seafile share, zips, indexing, folder check
    extract/          OME-XML metadata and pixel statistics of an image
    pipeline/         the worker pool, work queue (rows), locks, rclone uploads, janitor
"""
