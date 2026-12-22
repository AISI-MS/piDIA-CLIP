import re

class LogParser:
    def __init__(self, log_file):
        self.log_file = log_file
        self.fields = {
            'RT window': None,
            'IM window': None,
            'Peak width': None,
            'Scan window radius': None
        }

    def parse(self):
        # Regexes to capture the desired fields (handles a number after the field)
        patterns = {
            'RT window': re.compile(r'RT window set to ([0-9.+-eE]+)'),
            'IM window': re.compile(r'IM window set to ([0-9.+-eE]+)'),
            'Peak width': re.compile(r'Peak width: ([0-9.+-eE]+)'),
            'Scan window radius': re.compile(r'Scan window radius set to ([0-9.+-eE]+)')
        }

        with open(self.log_file, 'r') as f:
            for line in f:
                for key, pattern in patterns.items():
                    match = pattern.search(line)
                    if match:
                        self.fields[key] = float(match.group(1))
        return self.fields