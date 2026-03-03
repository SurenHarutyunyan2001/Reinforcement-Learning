# Install an older version of numpy (e.g. 1.21.0) where np.bool8 is supported
# pip install numpy==1.21.0

import numpy as np

class NurseSchedulingProblem:
    # This class encapsulates the task of scheduling nurse shifts.
    def __init__(self, hardConstraintPenalty):
        # param hardConstraintPenalty: penalty coefficient for violating a hard constraint
        self.hardConstraintPenalty = hardConstraintPenalty

        # List of nurses
        self.nurses = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']

        # Nurses preferences for shifts - morning, evening, night
        self.shiftPreference = [[1, 0, 0], [1, 1, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1], [1, 1, 1], [0, 1, 1], [1, 1, 1]]

        # Minimum and maximum number of nurses for each shift - morning, evening, night
        self.shiftMin = [2, 2, 1]
        self.shiftMax = [3, 4, 2]

        # Maximum number of shifts per week for each nurse
        self.maxShiftsPerWeek = 5

        # The number of weeks for which the schedule is created
        self.weeks = 1

        # Useful values
        self.shiftPerDay = len(self.shiftMin)
        self.shiftsPerWeek = 7 * self.shiftPerDay

    def __len__(self):
        # return: number of shifts in the schedule
        return len(self.nurses) * self.shiftsPerWeek * self.weeks

    def getCost(self, schedule):
        # Calculates the total cost of various violations in a given schedule
        # param schedule: a list of binary values ​​describing this schedule
        # return: calculated cost

        if len(schedule) != self.__len__():
            raise ValueError("The schedule list size must be equal to", self.__len__())

        # Convert the entire schedule into a dictionary with a separate schedule for each nurse.
        nurseShiftsDict = self.getNurseShifts(schedule)

        # Consider various violations
        consecutiveShiftViolations = self.countConsecutiveShiftViolations(nurseShiftsDict)
        shiftsPerWeekViolations = self.countShiftsPerWeekViolations(nurseShiftsDict)[1]
        nursesPerShiftViolations = self.countNursesPerShiftViolations(nurseShiftsDict)[1]
        shiftPreferenceViolations = self.countShiftPreferenceViolations(nurseShiftsDict)

        # Calculate the cost of violations
        hardContstraintViolations = consecutiveShiftViolations + nursesPerShiftViolations + shiftsPerWeekViolations
        softContstraintViolations = shiftPreferenceViolations

        return self.hardConstraintPenalty * hardContstraintViolations + softContstraintViolations

    def getNurseShifts(self, schedule):
        # Converts the entire schedule into a dictionary with a separate schedule for each nurse
        # param schedule: a list of binary values ​​describing this schedule
        # return: a dictionary where each nurse is the key and the corresponding shifts are the value
        
        shiftsPerNurse = self.__len__() // len(self.nurses)
        nurseShiftsDict = {}
        shiftIndex = 0

        for nurse in self.nurses:
            nurseShiftsDict[nurse] = schedule[shiftIndex:shiftIndex + shiftsPerNurse]
            shiftIndex += shiftsPerNurse

        return nurseShiftsDict

    def countConsecutiveShiftViolations(self, nurseShiftsDict):
        # Calculates violations based on the shift sequence in the schedule
        # param nurseShiftsDict: A dictionary with a separate schedule for each nurse
        # return: number of violations found
        
        violations = 0
        # Through the shifts of each nurse
        for nurseShifts in nurseShiftsDict.values():
            # Looking for two consecutive '1's'
            for shift1, shift2 in zip(nurseShifts, nurseShifts[1:]):
                if shift1 == 1 and shift2 == 1:
                    violations += 1
        return violations

    def countShiftsPerWeekViolations(self, nurseShiftsDict):
        # Counts violations based on the number of shifts per week for each nurse
        # param nurseShiftsDict: A dictionary with a separate schedule for each nurse
        # return: number of violations found
        
        violations = 0
        weeklyShiftsList = []
        # Through the shifts of each nurse
        for nurseShifts in nurseShiftsDict.values():                                        # All shifts of one nurse
            # Through the shifts each week
            for i in range(0, self.weeks * self.shiftsPerWeek, self.shiftsPerWeek):
                # Count all the '1's' for the week
                weeklyShifts = sum(nurseShifts[i : i + self.shiftsPerWeek])
                weeklyShiftsList.append(weeklyShifts)
                if weeklyShifts > self.maxShiftsPerWeek:
                    violations += weeklyShifts - self.maxShiftsPerWeek

        return weeklyShiftsList, violations

    def countNursesPerShiftViolations(self, nurseShiftsDict):
        # Counts violations based on the number of nurses per shift
        # param nurseShiftsDict: A dictionary with a separate schedule for each nurse
        # return: number of violations found
        
        # Sum up the shifts of all nurses
        totalPerShiftList = [sum(shift) for shift in zip(*nurseShiftsDict.values())]

        violations = 0
        # Through all shifts and count violations
        for shiftIndex, numOfNurses in enumerate(totalPerShiftList):
            dailyShiftIndex = shiftIndex % self.shiftPerDay                                 # -> 0, 1 или 2 для 3 смен в день
            if (numOfNurses > self.shiftMax[dailyShiftIndex]):
                violations += numOfNurses - self.shiftMax[dailyShiftIndex]
            elif (numOfNurses < self.shiftMin[dailyShiftIndex]):
                violations += self.shiftMin[dailyShiftIndex] - numOfNurses

        return totalPerShiftList, violations

    def countShiftPreferenceViolations(self, nurseShiftsDict):
        # Counts violations of nurses' schedule preferences
        # param nurseShiftsDict: dictionary with a separate schedule for each nurse
        # return: number of violations found
        
        violations = 0
        for nurseIndex, shiftPreference in enumerate(self.shiftPreference):
            # Duplicate the shift preferences for the days of the period
            preference = shiftPreference * (self.shiftsPerWeek // self.shiftPerDay)
            # Through the shifts and compare them with preferences
            shifts = nurseShiftsDict[self.nurses[nurseIndex]]
            for pref, shift in zip(preference, shifts):
                if pref == 0 and shift == 1:
                    violations += 1

        return violations

    def printScheduleInfo(self, schedule):
        # Displays information about the schedule and violations
        # param schedule: a list of binary values ​​describing this schedule
        
        nurseShiftsDict = self.getNurseShifts(schedule)

        print("Schedule for each nurse:")
        for nurse in nurseShiftsDict:                                                       # All shifts of one nurse
            print(nurse, ":", nurseShiftsDict[nurse])

        print("Shift sequence violations = ", self.countConsecutiveShiftViolations(nurseShiftsDict))
        print()

        weeklyShiftsList, violations = self.countShiftsPerWeekViolations(nurseShiftsDict)
        print("Shifts by week = ", weeklyShiftsList)
        print("Violations by shift per week = ", violations)
        print()

        totalPerShiftList, violations = self.countNursesPerShiftViolations(nurseShiftsDict)
        print("Nurses on shift = ", totalPerShiftList)
        print("Violations in the number of nurses per shift = ", violations)
        print()

        shiftPreferenceViolations = self.countShiftPreferenceViolations(nurseShiftsDict)
        print("Shift preference violations = ", shiftPreferenceViolations)
        print()

def main():
    nurses = NurseSchedulingProblem(10)

    randomSolution = np.random.randint(2, size=len(nurses))
    print("Random decision = ")
    print(randomSolution)
    print()

    nurses.printScheduleInfo(randomSolution)

    print("Total cost = ", nurses.getCost(randomSolution))

if __name__ == "__main__":
    main()