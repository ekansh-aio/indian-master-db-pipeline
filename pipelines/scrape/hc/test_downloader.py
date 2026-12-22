import unittest

from pipelines.scrape.hc.downloader import _extract_pdf_fragment


class ExtractPdfFragmentTests(unittest.TestCase):
    def test_accepts_legacy_javascript_prefix(self):
        onclick = (
            "javascript:open_pdf('0','','cnrorders/taphc/orders/2017/x.pdf#page=&search=%20');"
        )
        self.assertEqual(
            _extract_pdf_fragment(onclick),
            "cnrorders/taphc/orders/2017/x.pdf",
        )

    def test_accepts_current_portal_format_without_prefix(self):
        onclick = (
            "open_pdf('0','','court/cnrorders/hc_cis_mas/orders/"
            "HCMA010849432023_1_2026-10-07.pdf#page=&search=%20');"
        )
        self.assertEqual(
            _extract_pdf_fragment(onclick),
            "court/cnrorders/hc_cis_mas/orders/HCMA010849432023_1_2026-10-07.pdf",
        )

    def test_accepts_double_quotes(self):
        onclick = 'open_pdf("0", "", "cnrorders/taphc/orders/2017/x.pdf#page=1");'
        self.assertEqual(_extract_pdf_fragment(onclick), "cnrorders/taphc/orders/2017/x.pdf")


if __name__ == "__main__":
    unittest.main()
