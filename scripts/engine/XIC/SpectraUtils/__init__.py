from .XICExtractor import XICExtractor

def __getattr__(name):
    if name == 'TimsXICExtractor':
        from .TimsXICExtractor import TimsXICExtractor
        return TimsXICExtractor
    raise AttributeError(name)
