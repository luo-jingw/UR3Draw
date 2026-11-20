"""Character lists used to measure glyph source coverage."""


class CharSets:
    @staticmethod
    def gb2312_level1() -> list[str]:
        """GB2312 level-1 hanzi in code order: bytes 0xB0A1-0xD7F9 (rows B0-D7, cells A1-FE) decoded with Python's
        gb2312 codec, skipping byte pairs the codec rejects (D7FA-D7FE). 3,755 characters."""
        chars: list[str] = []
        for row in range(0xB0, 0xD8):
            for cell in range(0xA1, 0xFF):
                try:
                    chars.append(bytes([row, cell]).decode("gb2312"))
                except UnicodeDecodeError:
                    continue
        return chars
