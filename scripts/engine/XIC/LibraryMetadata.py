"""Slot-aligned library metadata; never sort or deduplicate transitions."""
ANNOTATION_COLUMNS = {
    'frag_type': 'Fragment.Type',
    'frag_charge': 'Fragment.Charge',
    'frag_series_number': 'Fragment.Series.Number',
    'frag_loss_type': 'Fragment.Loss.Type',
    'frag_exclude_from_quant': 'Exclude.From.Quant',
}
FRAGMENT_FIELDS = tuple(ANNOTATION_COLUMNS) + ('frag_library_row_index',)
SOURCE_FIELDS = ('source_decoy', 'library_source_path',
                 'report_source_path', 'source_report_row_index')
