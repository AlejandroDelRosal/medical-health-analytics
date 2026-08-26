import numpy as np

"""Influenza in a boarding school. British Medical Journal 1978, 1(6112),
p. 587. 763 boys, one initially infective, confined to bed by day."""

POPULATION = 763
INITIAL_INFECTED = 1
DAYS = np.arange(1, 15)
IN_BED = np.array([3, 8, 28, 76, 222, 293, 257, 237, 192, 126, 70, 28, 12, 5])
