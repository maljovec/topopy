#include "utils.h"
#include <utility>

std::pair<int, int> sortedPair(int a, int b)
{
  std::pair<int, int> myPair;
  if (a < b)
  {
    myPair = std::pair<int, int>(a, b);
  }
  else
  {
    myPair = std::pair<int, int>(b, a);
  }
  return myPair;
}
