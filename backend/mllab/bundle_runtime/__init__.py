"""Code that ships inside exported bundles, copied file by file. Each module here imports only numpy (and, for the
boosters, their own library), never mllab, so the copy runs in any project. Tests import these same files, so what
is tested is what users get."""
