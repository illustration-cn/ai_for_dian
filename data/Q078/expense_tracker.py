"""个人记账本：一个便于初学者阅读和改进的命令行小项目。"""
import csv
from datetime import datetime
from pathlib import Path

DATA_FILE = Path(__file__).with_name("expenses.csv")


def load_expenses(filename=DATA_FILE):
    """从 CSV 读取账目；文件不存在时返回空列表。"""
    expenses = []
    if not Path(filename).exists():
        return expenses

    with open(filename, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            expenses.append({
                "id": int(row["id"]),
                "date": row["date"],
                "category": row["category"],
                "amount": float(row["amount"]),
                "note": row["note"],
            })
    return expenses


def save_expenses(expenses, filename=DATA_FILE):
    """将账目保存到 CSV。"""
    with open(filename, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=["id", "date", "category", "amount", "note"]
        )
        writer.writeheader()
        for expense in expenses:
            writer.writerow(expense)


def add_expense(expenses, date, category, amount, note=""):
    """添加一条账目，返回新记录。"""
    # 初学者方案：使用浮点数处理金额，之后可以讨论精度问题。
    amount = float(amount)
    if amount <= 0:
        raise ValueError("金额必须大于 0")
    datetime.strptime(date, "%Y-%m-%d")
    if not category.strip():
        raise ValueError("类别不能为空")

    new_id = max([item["id"] for item in expenses], default=0) + 1
    expense = {
        "id": new_id,
        "date": date,
        "category": category.strip(),
        "amount": amount,
        "note": note.strip(),
    }
    expenses.append(expense)
    return expense


def delete_expense(expenses, expense_id):
    """删除指定编号的账目；返回是否删除成功。"""
    for item in expenses:
        if item["id"] == expense_id:
            expenses.remove(item)
            return True
    return False


def find_expenses(expenses, keyword):
    """按类别或备注进行不区分大小写的关键词检索。"""
    keyword = keyword.lower().strip()
    return [
        item for item in expenses
        if keyword in item["category"].lower() or keyword in item["note"].lower()
    ]


def calculate_total(expenses):
    """计算账目金额总和。"""
    return round(sum(item["amount"] for item in expenses), 2)


def category_summary(expenses):
    """按类别汇总金额。"""
    summary = {}
    for item in expenses:
        category = item["category"]
        if category not in summary:
            summary[category] = 0.0
        summary[category] += item["amount"]
    for category in summary:
        summary[category] = round(summary[category], 2)
    return summary


def print_expenses(expenses):
    if not expenses:
        print("目前没有账目。")
        return
    print(f"{'编号':<6} {'日期':<12} {'类别':<10} {'金额':>10} 备注")
    print("-" * 58)
    for item in expenses:
        print(
            f"{item['id']:<6} {item['date']:<12} "
            f"{item['category']:<10} {item['amount']:>10.2f} {item['note']}"
        )


def main():
    try:
        expenses = load_expenses()
    except (OSError, ValueError, KeyError) as error:
        print(f"读取账目失败：{error}")
        return

    while True:
        print("\n===== 我的记账本 =====")
        print("1. 查看全部账目")
        print("2. 添加一笔支出")
        print("3. 删除一笔支出")
        print("4. 搜索账目")
        print("5. 查看统计")
        print("0. 保存并退出")
        choice = input("请选择：").strip()

        if choice == "1":
            print_expenses(expenses)
        elif choice == "2":
            try:
                date = input("日期 (YYYY-MM-DD)：").strip()
                category = input("类别：")
                amount = input("金额：")
                note = input("备注（可留空）：")
                item = add_expense(expenses, date, category, amount, note)
                print(f"添加成功，编号：{item['id']}")
            except ValueError as error:
                print(f"输入不正确：{error}")
        elif choice == "3":
            try:
                expense_id = int(input("要删除的编号："))
                print("删除成功" if delete_expense(expenses, expense_id) else "未找到该编号")
            except ValueError:
                print("编号必须是整数")
        elif choice == "4":
            keyword = input("搜索关键词：")
            print_expenses(find_expenses(expenses, keyword))
        elif choice == "5":
            print(f"总支出：{calculate_total(expenses):.2f} 元")
            for category, total in category_summary(expenses).items():
                print(f"  {category}：{total:.2f} 元")
        elif choice == "0":
            try:
                save_expenses(expenses)
                print("保存成功，再见！")
                break
            except OSError as error:
                print(f"保存失败：{error}")
        else:
            print("无效选项，请重新选择。")


if __name__ == "__main__":
    main()
