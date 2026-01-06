import pandas as pd
import numpy as np
from sklearn import linear_model
import math

def gradient_descent(x,y):
    m_curr = b_curr = 0
    iterations = 10000
    learning_rate = 0.08
    cost = 0

    n = len(x)

    for i in range(iterations):
        y_predicted = m_curr * x + b_curr
        md = -(2/n)*sum(x*(y-y_predicted))
        bd = -(2/n)*sum(y-y_predicted)

        m_curr = m_curr - learning_rate * md
        b_curr = b_curr - learning_rate * bd

        new_cost = (1/n)*sum([val**2 for val in (y-y_predicted)])

        if math.isclose(cost,new_cost,rel_tol=1e-20):
            return {
                'Iteration': i,
                'cost': float(cost),
                'coefficient': float(m_curr),
                'intercept': float(b_curr)
            }

        cost = new_cost

        # print(f'Iteration {i} cost {cost} m {m_curr} b {b_curr}')


a = np.array([1,2,3,4,5])
b = np.array([5,7,9,11,13])

print(gradient_descent(a,b))

df = pd.DataFrame({
    'maths': [1,2,3,4,5],
    'cs': [5,7,8,11,13]
})

# training model for the same data, to get coefficient & intercept
reg = linear_model.LinearRegression()
reg.fit(df[['maths']],df.cs)
print(reg.coef_,reg.intercept_)

