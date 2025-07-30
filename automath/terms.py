import sympy as sp


def trace_denominator(L: int):
    def terms():
        for t in range(1, L+1):
            part1 = [f'W{i}' for i in reversed(range(t+1, L+1))] if t < L else ['I']
            part2 = [f'W{i}' for i in reversed(range(1, t))] if t > 1 else ['I']
            part1_product = ' * '.join(part1)
            part2_product = ' * '.join(part2)
            yield f'norm2({part1_product})^2 * norm2({part2_product})^2'
    return ' + '.join(list(terms()))

if __name__ == '__main__':
    print(trace_denominator(4))