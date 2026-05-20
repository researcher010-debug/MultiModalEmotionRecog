from multiprocessing import Process

from matplotlib import pyplot as plt

plt.rcParams["font.family"] = "IBM Plex Mono"

CLASSES = ["Negative", "Neutral", "Positive"]


def get_chunks(list_, n):
    return [list_[i_ * n : (i_ + 1) * n] for i_ in range((len(list_) + n - 1) // n)]


def do_multi_process(target, v_path, sd):
    processes = {}
    for w in range(1, len(v_path) + 1):
        p = Process(target=target, args=(v_path[w - 1], sd))
        p.start()
        processes[w] = p
    while processes:
        for w in range(1, len(v_path) + 1):
            if w in processes:
                p = processes[w]
                if not p.is_alive():
                    p.terminate()
                    p.kill()
                    del processes[w]
