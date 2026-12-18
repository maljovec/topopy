#ifndef UTILS_H
#define UTILS_H

#include <utility>

/**
 * Helper method that creates a pair of integers in sorted order from two
 * arbitrarily sorted incoming values
 * @param a integer to order
 * @param b integer to order
 */
std::pair<int, int> sortedPair(int a, int b);

#endif // UTILS_H
