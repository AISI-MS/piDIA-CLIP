"""DIA-NN sources for target and decoy candidates in both rounds."""
from dataclasses import dataclass


@dataclass(frozen=True)
class CandidatePolicy:
    source: str
    mode: str
    target: str
    decoy: str

    @property
    def versions(self):
        return tuple(dict.fromkeys((self.target, self.decoy)))

    def columns(self, version):
        if version not in self.versions:
            raise ValueError(f'Unexpected DIA-NN {version} for {self.source}')
        if self.target == self.decoy:
            return 'report_path', 'library_path'
        side = 'target' if version == self.target else 'decoy'
        return side + '_report_path', side + '_library_path'


POLICIES = {
    '2.0': CandidatePolicy('diann20', 'direct20', '2.0', '2.0'),
    '2.3.2': CandidatePolicy('diann232', 'direct232', '2.3.2', '2.3.2'),
    '2.7': CandidatePolicy('diann27_target_diann232_decoy', 'mixed', '2.7', '2.3.2'),
}
BY_SOURCE = {v.source: v for v in POLICIES.values()}
BY_MODE = {v.mode: v for v in POLICIES.values()}
