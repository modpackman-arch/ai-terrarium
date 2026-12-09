WIDTH = 64
HEIGHT = 40
MIN_WIDTH = 32
MIN_HEIGHT = 24
MAX_SIDE = 256


def dimensions(run):
    return run.get("width", WIDTH), run.get("height", HEIGHT)
