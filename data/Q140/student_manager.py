import csv
import os

FILE_NAME = "students.csv"
students = []


# 读取学生数据
def load_data():
    students.clear()

    if not os.path.exists(FILE_NAME):
        return

    with open(FILE_NAME, "r", encoding="utf-8-sig",
              newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            row["math"] = float(row["math"])
            row["english"] = float(row["english"])
            row["python"] = float(row["python"])
            students.append(row)


# 保存学生数据
def save_data():
    with open(FILE_NAME, "w", encoding="utf-8-sig",
              newline="") as file:
        fieldnames = [
            "id", "name", "math", "english", "python"
        ]

        writer = csv.DictWriter(
            file, fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(students)


# 根据学号查找学生
def find_student(student_id):
    for student in students:
        if student["id"] == student_id:
            return student

    return None


# 添加学生
def add_student():
    student_id = input("请输入学号：").strip()

    if not student_id:
        print("学号不能为空")
        return

    if find_student(student_id):
        print("该学号已存在")
        return

    name = input("请输入姓名：").strip()

    if not name:
        print("姓名不能为空")
        return

    try:
        math = float(input("数学成绩："))
        english = float(input("英语成绩："))
        python_score = float(input("Python成绩："))

        scores = [math, english, python_score]

        if any(not 0 <= score <= 100 for score in scores):
            print("成绩必须在0到100之间")
            return

    except ValueError:
        print("成绩输入错误")
        return

    student = {
        "id": student_id,
        "name": name,
        "math": math,
        "english": english,
        "python": python_score
    }

    students.append(student)
    save_data()

    print("添加成功")


# 显示全部学生
def show_students():
    if not students:
        print("暂无学生信息")
        return

    for student in students:
        print(
            f"学号：{student['id']} "
            f"姓名：{student['name']} "
            f"数学：{student['math']} "
            f"英语：{student['english']} "
            f"Python：{student['python']}"
        )


# 修改成绩
def update_score():
    student_id = input("请输入学号：").strip()
    student = find_student(student_id)

    if student is None:
        print("学生不存在")
        return

    subject = input(
        "请输入科目(math/english/python)："
    ).strip()

    if subject not in ["math", "english", "python"]:
        print("科目不存在")
        return

    try:
        score = float(input("请输入新成绩："))

        if not 0 <= score <= 100:
            print("成绩范围错误")
            return

    except ValueError:
        print("请输入有效数字")
        return

    student[subject] = score
    save_data()

    print("修改成功")


# 删除学生
def delete_student():
    student_id = input("请输入学号：").strip()
    student = find_student(student_id)

    if student is None:
        print("学生不存在")
        return

    students.remove(student)
    save_data()

    print("删除成功")


# 根据姓名搜索学生
def search_student():
    keyword = input("请输入姓名关键词：").strip()

    results = []

    for student in students:
        if keyword.lower() in student["name"].lower():
            results.append(student)

    if not results:
        print("没有找到匹配的学生")
        return

    for student in results:
        print(
            student["id"],
            student["name"]
        )


# 计算平均成绩
def calculate_average():
    if not students:
        print("暂无成绩数据")
        return

    class_total = 0

    for student in students:
        average = (
            student["math"]
            + student["english"]
            + student["python"]
        ) / 3

        class_total += average

        print(
            f"{student['name']}的平均分："
            f"{average:.2f}"
        )

    class_average = class_total / len(students)

    print(f"全班平均分：{class_average:.2f}")


# 主菜单
def main():
    load_data()

    while True:
        print("\n===== 学生成绩管理系统 =====")
        print("1. 添加学生")
        print("2. 查看学生")
        print("3. 修改成绩")
        print("4. 删除学生")
        print("5. 搜索学生")
        print("6. 成绩统计")
        print("0. 退出系统")

        choice = input("请选择功能：").strip()

        if choice == "1":
            add_student()
        elif choice == "2":
            show_students()
        elif choice == "3":
            update_score()
        elif choice == "4":
            delete_student()
        elif choice == "5":
            search_student()
        elif choice == "6":
            calculate_average()
        elif choice == "0":
            save_data()
            print("程序结束")
            break
        else:
            print("无效选项，请重新输入")


if __name__ == "__main__":
    main()
