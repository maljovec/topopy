#include "UnionFind.h"

#include <map>
#include <stdexcept>
#include <string>

void UnionFind::MakeSet(int item)
{
  if (sets.find(item) != sets.end())
  {
    throw std::logic_error("Singleton " + std::to_string(item) +
                           " already exists");
  }
  sets.emplace(item, Singleton(item));
}

int UnionFind::Find(int item)
{
  if (sets.find(item) == sets.end())
  {
    MakeSet(item);
  }

  int root = item;
  while (sets.at(root).parent != root)
  {
    root = sets.at(root).parent;
  }

  // Path compression: point everything on the way up straight at the root
  while (item != root)
  {
    const int next = sets.at(item).parent;
    sets.at(item).parent = root;
    item = next;
  }
  return root;
}

void UnionFind::Union(int x, int y)
{
  const int xRoot = Find(x);
  const int yRoot = Find(y);
  if (xRoot == yRoot)
  {
    return;
  }

  if (sets.at(xRoot).rank < sets.at(yRoot).rank ||
      (sets.at(xRoot).rank < sets.at(yRoot).rank && xRoot < yRoot))
  {
    sets.at(xRoot).parent = yRoot;
    sets.at(yRoot).rank = sets.at(yRoot).rank + 1;
  }
  else
  {
    sets.at(yRoot).parent = xRoot;
    sets.at(xRoot).rank = sets.at(xRoot).rank + 1;
  }
}
