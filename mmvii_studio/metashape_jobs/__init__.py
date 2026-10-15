"""Scripts that run inside Metashape (`metashape -r <script> <job.json>`), not in Studio.

They use Metashape's bundled Python (3.9) and its `Metashape` module, so keep them free of
Studio imports and of syntax newer than Python 3.9.
"""
