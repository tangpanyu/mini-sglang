import tempfile
import struct
import unittest
from pathlib import Path

from importer import carve_cuda_images, cuda_elf, elf_info, source_manifest


class SourceResolutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / 'src'
        self.source.mkdir()
        (self.source / 'kernel.cu').write_text('void kernel() {}\n')

    def tearDown(self):
        self.temp.cleanup()

    def test_existing_path_is_embedded_only_in_an_explicit_root(self):
        path = str(self.source / 'kernel.cu')
        self.assertEqual(source_manifest([path], [], [])['files'], {})
        files = source_manifest([path], [self.source], [])['files']
        self.assertEqual(files[path]['path'], path)
        self.assertFalse(files[path]['verified'])

    def test_same_basename_is_not_a_source_match(self):
        manifest = source_manifest(['/absent-build/kernel.cu'], [self.source], [])
        self.assertEqual(manifest['files'], {})

    def test_explicit_directory_mapping(self):
        path = '/old-build/src/kernel.cu'
        files = source_manifest([path], [], [{'from': '/old-build', 'to': str(self.root)}])['files']
        self.assertEqual(files[path]['path'], str(self.source / 'kernel.cu'))
        self.assertEqual(len(files[path]['sha256']), 64)

    def test_symlink_cannot_escape_a_selected_source_root(self):
        outside = self.root / 'outside.cu'
        outside.write_text('outside')
        (self.source / 'alias.cu').symlink_to(outside)
        self.assertEqual(source_manifest([str(self.source / 'alias.cu')], [self.source], [])['files'], {})
        self.assertEqual(source_manifest(['/old/alias.cu'], [], [{'from': '/old', 'to': str(self.source)}])['files'], {})

    def test_conflicting_directory_mappings_are_rejected(self):
        other = self.root / 'other'
        other.mkdir()
        (other / 'kernel.cu').write_text('different source')
        with self.assertRaisesRegex(ValueError, '多个匹配'):
            source_manifest(['/old/kernel.cu'], [], [{'from': '/old', 'to': str(self.source)}, {'from': '/old', 'to': str(other)}])


class InputValidationTests(unittest.TestCase):
    def test_host_or_truncated_elf_is_not_a_cubin(self):
        self.assertFalse(cuda_elf(b'\x7fELF\x02\x01'))
        self.assertFalse(cuda_elf(b'\x7fELF\x02\x01' + bytes(58)))
        with self.assertRaises(ValueError):
            elf_info(b'not a cubin')

    def test_carving_keeps_program_headers_after_the_section_table(self):
        blob = bytearray(256)
        struct.pack_into('<16sHHIQQQIHHHHHH', blob, 0, b'\x7fELF\x02\x01\x01' + bytes(9),
                         2, 190, 1, 0, 200, 72, 0, 64, 56, 1, 64, 2, 1)
        struct.pack_into('<IIQQQQIIQQ', blob, 136, 0, 3, 0, 0, 64, 1, 0, 0, 1, 0)
        extent, kernels = elf_info(blob)
        self.assertEqual(extent, 256)
        self.assertEqual(carve_cuda_images(b'host prefix' + blob + b'trailing'), [(11, bytes(blob))])
        with self.assertRaises(ValueError):
            elf_info(blob[:200])


if __name__ == '__main__':
    unittest.main()
