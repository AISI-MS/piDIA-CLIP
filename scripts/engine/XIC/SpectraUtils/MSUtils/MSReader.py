from tqdm import tqdm
import os
import multiprocessing
from .MSFileConverter import MSFileConverter
from .MGFConverter import MGFConverter
from .MZMLConverter import MZMLConverter

def mzml_chunk_to_spectra_objects(chunk):
    return [MZMLConverter.to_spectra_object(spectrum) for spectrum in chunk]

def mgf_chunk_to_spectra_objects(chunk):
    return [MGFConverter.to_spectra_object(spectrum) for spectrum in chunk]

def msfile_chunk_to_spectra_objects(chunk):
    return [MSFileConverter.to_spectra_object(spectrum) for spectrum in chunk]


class MSReader(object):
    def __init__(self, thread_num=None):
        super().__init__()
        if thread_num is None:
            self.thread_num = multiprocessing.cpu_count()
        else:
            self.thread_num = thread_num

    def read_to_spectra_objects(self, filename):
        """
        读取质谱文件并解析为SpectraObject对象

        Args:
            filename: 质谱文件路径

        Returns:
            SpectraObject: 包含Spectra数据的对象列表
        """
        if not os.path.exists(filename):
            raise ValueError(f"File does not exist: {filename}")

        if filename.endswith('.mzML'):
            return self._mzml_to_spectra_objects(filename)
        elif filename.endswith('.mgf'):
            return self._mgf_to_spectra_objects(filename)
        elif filename.endswith('.ms1') or filename.endswith('.ms2'):
            return self._msfile_to_spectra_objects(filename)
        else:
            raise ValueError(f"Unsupported file type: {filename}")

    def _mzml_to_spectra_objects(self, filename):
        """
        读取MZML文件并解析为SpectraObject对象列表

        Args:
            filename: mzML文件路径

        Returns:
            list: SpectraObject对象列表
        """
        from lxml import etree

        # Decode in file order without copying the complete XML through a
        # Manager and worker processes. Extraction still uses thread_num.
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

    def _mgf_to_spectra_objects(self, filename):
        """
        读取MGF文件并解析为SpectraObject对象

        Args:
            filename: MGF文件路径

        Returns:
            SpectraObject: 包含Spectra数据的对象
        """
        if not os.path.exists(filename):
            raise ValueError(f"File does not exist: {filename}")

        with open(filename, 'r') as file:
            lines = file.readlines()

        spectra_indices = [i for i, line in enumerate(lines) if line.startswith('BEGIN IONS')]
        spectra_indices.append(len(lines))

        spectras = []
        for i in range(len(spectra_indices) - 1):
            start_index = spectra_indices[i]
            end_index = spectra_indices[i + 1]
            spectras.append(lines[start_index:end_index])

        ms_objects = []
        if self.thread_num > 1:
            chunk_size = (len(spectras) + self.thread_num - 1) // self.thread_num
            spectras_chunks = [spectras[i*chunk_size:(i+1)*chunk_size] for i in range(self.thread_num)]

            with multiprocessing.Pool(processes=self.thread_num) as pool:
                results = list(tqdm(pool.imap(mgf_chunk_to_spectra_objects, spectras_chunks), total=len(spectras_chunks), desc="Converting lines to MSObject"))
                for ms_list in results:
                    ms_objects.extend(ms_list)
        else:
            ms_objects = [MGFConverter.to_spectra_object(spectrum) for spectrum in spectras]

        return ms_objects

    def _msfile_to_spectra_objects(self, filename):
        """
        读取MS1/MS2文件并解析为SpectraObject对象

        Args:
            filename: MS1/MS2文件路径

        Returns:
            SpectraObject: 包含Spectra数据的对象
        """
        if not os.path.exists(filename):
            raise ValueError(f"File does not exist: {filename}")

        with open(filename, 'r') as file:
            lines = file.readlines()

        spectra_indices = [i for i, line in enumerate(lines) if line.startswith('S')]
        spectra_indices.append(len(lines))

        spectras = []
        for i in range(len(spectra_indices) - 1):
            start_index = spectra_indices[i]
            end_index = spectra_indices[i + 1]
            spectras.append(lines[start_index:end_index])

        ms_objects = []
        if self.thread_num > 1:
            chunk_size = (len(spectras) + self.thread_num - 1) // self.thread_num
            spectras_chunks = [spectras[i*chunk_size:(i+1)*chunk_size] for i in range(self.thread_num)]

            with multiprocessing.Pool(processes=self.thread_num) as pool:
                results = list(tqdm(pool.imap(msfile_chunk_to_spectra_objects, spectras_chunks), total=len(spectras_chunks), desc="Converting lines to MSObject"))
                for ms_list in results:
                    ms_objects.extend(ms_list)
        else:
            ms_objects = [MSFileConverter.to_spectra_object(spectrum) for spectrum in spectras]

        return ms_objects
