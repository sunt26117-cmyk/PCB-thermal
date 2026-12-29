"""Check the Windows x64 EXE before release, without running the application.

PyInstaller's Windows build environment already supplies pefile. Read only
the PE resources, not the large embedded Python and CUDA archive.
"""
from pathlib import Path
import sys
from xml.etree import ElementTree as ET


def check_xml(data):
    asm = '{urn:schemas-microsoft-com:asm.v1}'
    root = ET.fromstring(data)
    if root.tag == asm+'assembly':
        for ref in root.findall(f'{asm}dependency/{asm}dependentAssembly/{asm}assemblyIdentity'):
            if (ref.get('type') == 'win32' and
                    ref.get('name') == 'Microsoft.Windows.Common-Controls' and
                    ref.get('version') == '6.0.0.0' and
                    ref.get('processorArchitecture', '').lower() in ('*', 'amd64') and
                    ref.get('publicKeyToken', '').lower() == '6595b64144ccf1df'):
                return
    raise ValueError('Missing Microsoft.Windows.Common-Controls v6 dependency for x64 (ordinal 380)')


def verify_manifest(exe):
    import pefile

    with pefile.PE(str(exe), fast_load=True) as pe:
        if pe.FILE_HEADER.Machine != 0x8664:
            raise ValueError('Expected an x64 Windows executable')
        pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY['IMAGE_DIRECTORY_ENTRY_RESOURCE']])
        # Windows activates resource type RT_MANIFEST (24), ID 1 at process
        # creation. A DLL manifest (ID 2) or an XML file inside the archive
        # cannot affect the launcher's imports.
        directory = getattr(pe, 'DIRECTORY_ENTRY_RESOURCE', None)
        checked = 0
        for kind in getattr(directory, 'entries', ()):
            if kind.id != 24:
                continue
            for item in kind.directory.entries:
                if item.id != 1:
                    continue
                for lang in item.directory.entries:
                    resource = lang.data.struct
                    check_xml(pe.get_data(resource.OffsetToData, resource.Size))
                    checked += 1
        if not checked:
            raise ValueError('Missing EXE RT_MANIFEST ID 1. COMCTL32 ordinal 380 may fail at startup.')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python verify_manifest.py path/to/application.exe')
    path = Path(sys.argv[1])
    verify_manifest(path)
    print(f'{path.name} | x64 | Common Controls v6 manifest OK')
