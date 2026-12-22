import base64
import re
import zlib
import numpy as np
from lxml import etree
from .MSObject import SpectraObject

class MZMLConverter:
    @staticmethod
    def to_spectra_object(spectrum: etree._Element | str) -> SpectraObject:
        """
        将mzML的Spectrum对象转换为SpectraObject

        Args:
            spectrum: MZMLObject中的Spectrum对象

        Returns:
            SpectraObject对象
        """
        # 创建MSObject
        spectra_object = SpectraObject()

        if not isinstance(spectrum, etree._Element):
            spectrum = etree.fromstring(spectrum)

        # 获取 namespace
        nsmap = spectrum.nsmap
        if None in nsmap:
            ns = {'ns': nsmap[None]}
        else:
            # 取第一个命名空间
            prefix = next(iter(nsmap))
            ns = {prefix: nsmap[prefix]}

        # 解析 scan number
        scan_number = -1
        if 'index' in spectrum.attrib:
            scan_number = int(spectrum.attrib.get('index')) + 1
        if 'id' in spectrum.attrib:
            id_str = spectrum.attrib.get('id', '')
            if 'scan=' in id_str:
                scan_number_str = id_str.split('scan=')[1]
                match = re.search(r'(\d+)', scan_number_str)
                if match:
                    scan_number = int(match.group(1))

        # 拆分子Element, 提取所有cvParam
        mz_array_element = None
        intensity_array_element = None
        cv_params = spectrum.findall('.//ns:cvParam', namespaces=ns)

        for child in spectrum.findall('.//ns:binaryDataArray', namespaces=ns):
            for cv_param in child.findall('.//ns:cvParam', namespaces=ns):
                if cv_param.attrib.get('accession') == 'MS:1000514':  # m/z array
                    mz_array_element = child
                    break
                if cv_param.attrib.get('accession') == 'MS:1000515':  # intensity array
                    intensity_array_element = child
                    break

        ms_level = 1
        retention_time = 0.0
        drift_time = 0.0
        scan_window = (0.0, 0.0)
        isolation_target = 0.0
        precursor_mz = 0.0
        precursor_charge = 0
        activation_method = 'unknown'
        activation_energy = 0.0
        isolation_window = (0.0, 0.0)

        for cv_param in cv_params:
            if cv_param.attrib.get('accession') == 'MS:1000511':  # ms level
                ms_level = int(cv_param.attrib.get('value', '0'))
            elif cv_param.attrib.get('accession') == 'MS:1000016':  # scan start time
                value = float(cv_param.attrib.get('value', '0'))
                unit = cv_param.attrib.get('unitAccession', '')
                # 转换为秒
                if unit == 'UO:0000031':  # minutes
                    retention_time = value * 60
                elif unit == 'UO:0000028':  # milliseconds
                    retention_time = value / 1000
                else:
                    retention_time = value
            elif cv_param.attrib.get('accession') == 'MS:1002476':  # ion mobility drift time
                value = float(cv_param.attrib.get('value', '0'))
                unit = cv_param.attrib.get('unitAccession', '')
                # 转换为秒
                if unit == 'UO:0000031':  # minutes
                    drift_time = value * 60
                elif unit == 'UO:0000028':  # milliseconds
                    drift_time = value / 1000
                else:
                    drift_time = value
            elif cv_param.attrib.get('accession') == 'MS:1000501':  # scan window lower limit
                scan_window = (float(cv_param.attrib.get('value', '0')), scan_window[1])
            elif cv_param.attrib.get('accession') == 'MS:1000500':  # scan window upper limit
                scan_window = (scan_window[0], float(cv_param.attrib.get('value', '0')))
            elif cv_param.attrib.get('accession') == 'MS:1000827':  # isolation window target m/z
                isolation_target = float(cv_param.attrib.get('value', '0'))
            elif cv_param.attrib.get('accession') == 'MS:1000828':  # isolation window lower offset
                isolation_window = (float(cv_param.attrib.get('value', '0')), isolation_window[1])
            elif cv_param.attrib.get('accession') == 'MS:1000829':  # isolation window upper offset
                isolation_window = (isolation_window[0], float(cv_param.attrib.get('value', '0')))
            elif cv_param.attrib.get('accession') == 'MS:1000744':  # selected ion m/z
                precursor_mz = float(cv_param.attrib.get('value', '0'))
            elif cv_param.attrib.get('accession') == 'MS:1000041':  # charge state
                precursor_charge = int(cv_param.attrib.get('value', '0'))
            elif cv_param.attrib.get('accession') in ['MS:1000133', 'MS:1000134', 'MS:1000422', 'MS:1000250']:
                activation_method = cv_param.attrib.get('name', 'unknown')
            elif cv_param.attrib.get('accession') == 'MS:1000045':  # collision energy
                activation_energy = float(cv_param.attrib.get('value', '0'))

        isolation_window = (isolation_target - isolation_window[0], isolation_target + isolation_window[1])

        # 设置MS级别
        spectra_object.set_level(ms_level)

        spectra_object.set_scan(scan_number, retention_time, drift_time, scan_window)

        ref_scan_number = -1
        precursor_element_list = spectrum.findall('.//ns:precursor', namespaces=ns)
        if len(precursor_element_list) > 0:
            precursor_element = precursor_element_list[0]
            if 'spectrumRef' in precursor_element.attrib:
                ref_id = precursor_element.attrib.get('spectrumRef', '')
                if 'scan=' in ref_id:
                    ref_scan_number = int(ref_id.split('scan=')[1].split()[0]) + 1

            spectra_object.set_precursor(precursor_mz, precursor_charge, ref_scan_number, activation_method, activation_energy, isolation_window)


        if mz_array_element is None:
            raise ValueError("m/z array is not found")

        if intensity_array_element is None:
            raise ValueError("intensity array is not found")

        mz_precision = 64  # 默认为双精度
        mz_compression = False
        for cv_param in mz_array_element.findall('.//ns:cvParam', namespaces=ns):
            if cv_param.attrib.get('accession') == 'MS:1000521':  # 32-bit float
                mz_precision = 32
            elif cv_param.attrib.get('accession') == 'MS:1000523':  # 64-bit float
                mz_precision = 64
            elif cv_param.attrib.get('accession') == 'MS:1000574':  # zlib compression
                mz_compression = True

        mz_array = mz_array_element.findall('.//ns:binary', namespaces=ns)[0].text

        intensity_precision = 64
        intensity_compression = False
        for cv_param in intensity_array_element.findall('.//ns:cvParam', namespaces=ns):
            if cv_param.attrib.get('accession') == 'MS:1000521':  # 32-bit float
                intensity_precision = 32
            elif cv_param.attrib.get('accession') == 'MS:1000523':  # 64-bit float
                intensity_precision = 64
            elif cv_param.attrib.get('accession') == 'MS:1000574':  # zlib compression
                intensity_compression = True

        intensity_array = intensity_array_element.findall('.//ns:binary', namespaces=ns)[0].text

        if mz_array is None or intensity_array is None:
            spectra_object.clear_peaks()
            return spectra_object

        mz_array = base64.b64decode(mz_array)
        if mz_compression:
            mz_array = zlib.decompress(mz_array)

        mz_array = np.frombuffer(
            mz_array, dtype=np.float32 if mz_precision == 32 else np.float64)

        intensity_array = base64.b64decode(intensity_array)
        if intensity_compression:
            intensity_array = zlib.decompress(intensity_array)

        intensity_array = np.frombuffer(
            intensity_array,
            dtype=np.float32 if intensity_precision == 32 else np.float64)

        # 如果找到了m/z和intensity数组，则添加峰值
        if len(mz_array) and len(intensity_array):
            assert len(mz_array) == len(intensity_array)
            spectra_object.clear_peaks()  # 清除现有峰值
            if not np.isfinite(mz_array).all():
                # Preserve Python sort's legacy behavior for NaN/Inf inputs.
                peaks = list(zip(mz_array.tolist(), intensity_array.tolist()))
                peaks.sort(key=lambda x: x[0])
            else:
                # Stable sort at original precision BEFORE float32 rounding.
                order = (None if np.all(mz_array[:-1] <= mz_array[1:])
                         else np.argsort(mz_array, kind='stable'))
                peaks = np.empty((len(mz_array), 2), dtype=np.float32)
                peaks[:, 0] = mz_array if order is None else mz_array[order]
                peaks[:, 1] = intensity_array if order is None else intensity_array[order]
            spectra_object.set_peaks(peaks)

        return spectra_object
