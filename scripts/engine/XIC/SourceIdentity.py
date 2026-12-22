"""Project and raw-file identity independent of the result output directory."""
from pathlib import Path
import logging
import re

def source_identity(raw_path, project_id=None):
    path=Path(raw_path).absolute()
    if project_id is not None:
        project=project_id.strip()
        if not project:raise ValueError('project_id cannot be blank')
    else:
        project=next((parent.name.upper() for parent in path.parents
                      if re.fullmatch(r'(?:PXD|MSV)\d+',parent.name,re.IGNORECASE)),None)
        if project is None:
            # Private projects can override this inference in [XIC Files].
            directory=path.parent.parent if path.parent.name==path.stem else path.parent
            project=directory.name
            if not project:raise ValueError('Cannot infer project_id; set it in [XIC Files]')
            logging.warning('No PXD/MSV ancestor for %s; inferred project_id=%s; '
                            'override with [XIC Files] project_id if needed',path,project)
    return {'project_id':project,'file_id':path.name}
