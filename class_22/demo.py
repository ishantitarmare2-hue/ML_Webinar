import matplotlib.pyplot as plt

days = [1, 2, 3, 4, 5]
marks = [40, 48, 55, 61, 72]

plt.plot(days, marks, marker="o", color="green")
plt.title("My test marks")
plt.xlabel("Test number")
plt.ylabel("Marks")
plt.grid(True)
plt.show()