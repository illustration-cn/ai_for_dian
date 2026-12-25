# 契约静态预检范围

2026-12-17：交接4.54、契约3.7；执行/Judge模型、拓扑、角色及质量扣分策略不变。

本模块只处理JSON、受限谓词和受限表达式，不执行模型生成的Python源码，不读取.env、不调用模型。

## 已统一的语义

- `$convertible:"integer"`与`int`表达式共用parse_integer：接受整数及去空白、带可选正负号的ASCII
  十进制整数字符串；拒绝bool、float（含1.0）、空串、小数/科学计数字符串、缺失、null和容器。
- `$int_range:{"min":0,"max":100}`基于同一转换结果判断闭区间；min/max均为整数且min<=max，
  至少提供一个端点。`number`表示integer或float，不能用来表示仅float。
- 谓词匹配、交集和蕴含使用相同真值分区：所有精确常量、整数边界及相邻值、未被常量占用的
  数字字符串表示和非数字字符串类。bool/null/缺失单独处理，不把有限夹具当作一般性证明。
- 父子路径属于同一JSON树。子属性存在蕴含祖先为object；有限父对象的字段值会约束子属性。
  平铺别名构造同一树；显式父项与其平铺子项混用会报歧义，不能利用别名制造不可能的输入。
- 覆盖求值先选择有效输出定义，再求值；被错误处理分支完整覆盖的失败转换不再提前执行。
  重复相等或互斥的无作用覆盖不授予额外优先权，规范化时省略并生成非阻断备注；原raw及哈希保留。

## 付费重跑前可发现的问题

1. 操作输入域没有保证转换、读取或对象前提，例如“任意字符串”不蕴含“可转整数”。
2. 错误处理分支未真正覆盖失败输入；仅排除几个具体坏样例不能证明通用安全。
3. `present`等谓词键漏写`$`，或普通对象中误写`{"literal":0}`；确需保留这些字面对象用明确包装。
4. 字面除法的非数值输入、除零、确定溢出；动态计算仍保留运行时有限值检查。
5. 通用机器字段exit_code/writes_input/output_exists的结果类型错误，特别是把bool当integer。
6. 父非对象但子字段必须存在、固定父对象与子值矛盾、冗余或无效覆盖等规则关系问题。
7. 夹具条件不命中会报告期望谓词和实际类型，缺失字段显示missing；虚拟*_valid字段不能替代转换
  前提，除非真实输入/夹具及规则确实定义其来源。检查器不会按字段名称臆测它已经计算。

覆盖分支的操作安全分析有64个分支的确定性展开上限；超出时报告尚未保证安全，不假装证明通过。
自然语言要求、错误码选择、多个失败同时出现时的业务优先级仍需Planner/Reviewer决定，程序不自动
选答案。不能承诺穷尽未来模型生成的所有错误，也不将核心问题降为质量扣分。

## 免费验证

```powershell
Set-Location "E:\pytest\lightAI\ai_for_dian"
$python = "C:\Users\illumination\.conda\envs\learn_agent\python.exe"
& $python ".\offline_preflight.py"
& $python ".\offline_contract_audit.py" `
    --report ".\results\contract-stage-20261217-005847-fe2b3bc1\stage_report.json"
```

审计默认成功退出表示读报告和审计完成；打印deterministic_checks_passed才是候选通过数。
使用`--fail-on-blockers`可在存在阻断时返回1。没有指定report时扫描本地契约阶段报告；
每次生成唯一offline-contract-audit目录，不修改历史文件。
即使静态通过，report仍明确reviewer_approved=false、delivery_passed=false；不能冒充正式通过。
此入口只审计契约结构和规则逻辑；完整执行入口仍检查题目相关的夹具覆盖、真实文件证据等前置条件。

当前275项全量离线测试通过。最新raw重放证据：
results/offline-static37-20261217-013421-cc7da2dd：R1/R4互斥，误报解除；原候选仍有真实问题。
results/offline-contract-audit-20261217-013636-33b21cd7：原稿及两份旧补丁均未通过新静态检查，模型调用0。
results/contract-stage-20261217-013637-bdc71462：离线协议夹具正常冻结，Token0。
