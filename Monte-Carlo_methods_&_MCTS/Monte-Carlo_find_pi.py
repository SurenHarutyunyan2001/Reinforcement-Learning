import random
 
def count_pi(n:int) -> float:
	# Total number of throws
    i:int = 0
	# How many of them were in the circle
    count:int = 0
    # Until we reached the final throw
    while i < n:
        # Randomly get x and y coordinates
        x:float = random.random()
        y:float = random.random()
        # Check whether we are in the circle or not.
        if (pow(x, 2) + pow(y, 2)) < 1:
			# If we hit, we increase the counter by 1
            count += 1
		# In any case, we increase the total counter
        i += 1
    # Calculate and return the number pi.
    return 4 * (count / n)

pi:int = count_pi(1000000)
print(pi)