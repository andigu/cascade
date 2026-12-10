"""Quantization: BatchNorm folding of a decoder with dense maps into its bf16 inference form
(`fold`), and integer QAT of the rapids decoder with a bit-exact integer export
(`qat`, `integer`).
"""
