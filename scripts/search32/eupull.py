import sys, time; sys.path.insert(0, "src"); from netspec.edge import quake_eu as eu
t = time.time(); print("Europe", eu.pull(int(sys.argv[1]), int(sys.argv[2])), round(time.time() - t), flush=True)
