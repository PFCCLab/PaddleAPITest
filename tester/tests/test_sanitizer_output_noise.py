"""sanitizer 已知噪声的回归测试。"""

from __future__ import annotations

from tester.runtime.sanitizer_output import analyze_sanitizer_output


def test_cudnn_duplicate_kernel_is_ignored():
    output = (
        '========= CUDA API Error: Duplicate entry kernels named "_ZN17cutlass__5x_cudnn6Kernel"\n'
        "=========     Saved host backtrace up to driver entry point at error\n"
        "=========         Host Frame: cudnnConvolutionBackwardFilter [0x9ebcc] in libcudnn_cnn.so\n"
        "========= \n"
    )
    analysis = analyze_sanitizer_output(output, 86, 86)
    assert analysis.only_ignored_diagnostics is True


def test_real_program_hit_is_not_ignored():
    output = (
        '========= Program hit CUDA_ERROR_ILLEGAL_ADDRESS (error 700) due to "an illegal memory access"\n'
        "=========     Saved host backtrace up to driver entry point at error\n"
        "========= \n"
    )
    analysis = analyze_sanitizer_output(output, 86, 86)
    assert analysis.only_ignored_diagnostics is False
