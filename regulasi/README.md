# Regulation snapshot

Local snapshot of tax statutes used as the retrieval corpus. The source is JDIH Kementerian Keuangan (the Ministry of Finance legal database). `snapshot_jdih.json` is the text that was searched. `peta_redflag.csv` maps each red-flag type to anchor articles. `teks_jangkar.json` holds the article text shown to the model.

The snapshot is not filtered by date. Systems read these three files only. They do not call the live JDIH service during a run.
