"""Read mzML spectra in file order for XIC extraction."""
import multiprocessing
import os

from lxml import etree

from .MZMLConverter import MZMLConverter


class MSReader:
    def __init__(self, thread_num=None):
        self.thread_num = multiprocessing.cpu_count() if thread_num is None else thread_num

    def read_to_spectra_objects(self, filename):
        if not os.path.exists(filename):
            raise ValueError(f"File does not exist: {filename}")
        if not filename.endswith('.mzML'):
            raise ValueError(f"Unsupported file type: {filename}")

        # Decode each spectrum before releasing its XML nodes.
        ms_objects = []
        for _, spectrum in etree.iterparse(
                filename, events=('end',), tag='{*}spectrum'):
            ms_objects.append(MZMLConverter.to_spectra_object(spectrum))
            spectrum.clear()
            while spectrum.getprevious() is not None:
                del spectrum.getparent()[0]
        if not ms_objects and self.thread_num > 1:
            raise ValueError("No spectrum found in the mzML file")
        return ms_objects
