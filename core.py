"""Целевые переменные и границы размеров."""
import numpy as np

TARGETS = {'hours': 'Трудозатраты (в часах)', 'days': 'Lead time'}

SIZE_LABELS = np.array(['XS', 'S', 'M', 'L', 'XL', 'extreme L'])

def sizes(values):
    """Explicit prototype convention: [0,16), [16,40), ... [320,+inf)."""
    a = np.asarray(values, dtype=float)
    if not np.isfinite(a).all() or (a < 0).any():
        raise ValueError('Размер требует конечных неотрицательных часов')
    return SIZE_LABELS[np.searchsorted([16, 40, 80, 160, 320], a, side='right')]
