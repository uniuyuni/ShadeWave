def perf(obj):
    """速度だけを見るテスト (メソッドかクラス) の印。

    並列実行やほかの作業の負荷で失敗するので、test-fast / test-full では動かさず、
    `pixi run test-perf` で 1 本ずつ動かす。結果の正しさを見るテストには付けない。
    """
    obj.perf_test = True
    return obj
