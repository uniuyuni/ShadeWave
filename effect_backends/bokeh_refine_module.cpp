// 玉ボケ補正の C++ 版 (bokeh_refine_*.cpp) を 1 つにまとめる Python の拡張モジュール。
// 計算の関数 (br_*) は C の関数のまま外に出し、cores/bokeh_refine/native.py が ctypes で呼ぶ (呼んでいる間は GIL が外れる)。
// 結果は Python 版とビット一致させている。Python 版の計算を変えたら、こちらも同じように変える。
#include <Python.h>
#include <opencv2/core/version.hpp>

static PyModuleDef definition = {PyModuleDef_HEAD_INIT, "_bokeh_refine_cpu", nullptr, -1, nullptr};

PyMODINIT_FUNC PyInit__bokeh_refine_cpu() {
    PyObject* m = PyModule_Create(&definition);
    if (m) PyModule_AddStringConstant(m, "opencv_version", CV_VERSION);
    return m;
}
