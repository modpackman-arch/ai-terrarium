WIDTH = 64
HEIGHT = 40
MIN_WIDTH = 1
MIN_HEIGHT = 1
MAX_SIDE = 256


def dimensions(run):
    return run.get("width", WIDTH), run.get("height", HEIGHT)
