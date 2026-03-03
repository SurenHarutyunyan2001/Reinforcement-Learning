# Install an older version of numpy (e.g. 1.21.0) where np.bool8 is supported:
# pip install numpy==1.21.0

import numpy as np

class Knapsack01Problem:
    # This class encapsulates the 0-1 knapsack problem from RosettaCode.org.
    def __init__(self):
        # Initialization of instance variables
        self.items = []
        self.maxCapacity = 0

        # Data initialization
        self.__initData()

    def __len__(self):
        # return: the total number of items specified in the problem
        return len(self.items)

    def __initData(self):
        # Initializes the 0-1 knapsack problem data from RosettaCode.org
        self.items = [
            ("map", 9, 150),
            ("compass", 13, 35),
            ("water", 153, 200),
            ("sandwich", 50, 160),
            ("glucose", 15, 60),
            ("tin", 68, 45),
            ("banana", 27, 60),
            ("apple", 39, 40),
            ("cheese", 23, 30),
            ("beer", 52, 10),
            ("suntan cream", 11, 70),
            ("camera", 32, 30),
            ("t-shirt", 24, 15),
            ("trousers", 48, 10),
            ("umbrella", 73, 40),
            ("waterproof trousers", 42, 70),
            ("waterproof overclothes", 43, 75),
            ("note-case", 22, 80),
            ("sunglasses", 7, 20),
            ("towel", 18, 12),
            ("socks", 4, 50),
            ("book", 30, 10)
        ]

        self.maxCapacity = 400

    def getValue(self, zeroOneList):
        # Calculates the cost of the selected items in the list, ignoring items that would cause the maximum weight to be exceeded.
        # param zeroOneList: a list of 0/1 values ​​corresponding to the list of task items. '1' means the item is selected.
        # return: calculated cost
        
        totalWeight = totalValue = 0

        for i in range(len(zeroOneList)):
            item, weight, value = self.items[i]
            if totalWeight + weight <= self.maxCapacity:
                totalWeight += zeroOneList[i] * weight
                totalValue += zeroOneList[i] * value
        return totalValue

    def printItems(self, zeroOneList):
        # Removes the selected items from the list, ignoring items that would cause the maximum weight to be exceeded.
        # param zeroOneList: a list of 0/1 values ​​corresponding to the list of task items. '1' means the item is selected.
        totalWeight = totalValue = 0

        for i in range(len(zeroOneList)):
            item, weight, value = self.items[i]
            if totalWeight + weight <= self.maxCapacity:
                if zeroOneList[i] > 0:
                    totalWeight += weight
                    totalValue += value
                    print("- Adding {}: weight = {}, cost = {}, accumulated weight = {}, accumulated cost = {}".format(item, weight, value, totalWeight, totalValue))
        print("- Total weight = {}, Total cost = {}".format(totalWeight, totalValue))

def main():
    # Create a task instance
    knapsack = Knapsack01Problem()

    # Create a random solution and evaluate it
    randomSolution = np.random.randint(2, size = len(knapsack))
    print("Random decision = ")
    print(randomSolution)
    knapsack.printItems(randomSolution)

if __name__ == "__main__":
    main()