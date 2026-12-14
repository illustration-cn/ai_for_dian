# Python 项目一次性多 Agent 诊断（规则版）

不调用大模型或外部 API。三个规则诊断 Agent 分别检查环境、依赖、代码错误，由一个汇总 Agent 汇总并按规则优先级排序。不会执行项目代码。

## 使用

```bash
python diagnose.py --project . --log example_error.log --output diagnosis.json
```

要诊断自己的项目：将 `--project` 指向项目根目录，将报错 Traceback 保存成 UTF-8 文本文件并通过 `--log` 传入。

此工具是可验证的诊断原型，不保证找到唯一根因；运行诊断脚本的 Python 环境也不一定是报错项目所用环境。
