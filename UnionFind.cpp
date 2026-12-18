#include "UnionFind.h"

#include <stdexcept>
#include <string>

UnionFind::UnionFind() {}

UnionFind::~UnionFind()
{
  for (std::map<int, Singleton *>::iterator iter = sets.begin();
       iter != sets.end(); iter++)
  {
    delete iter->second;
  }
}

void UnionFind::MakeSet(int id)
{
  if (sets.find(id) != sets.end())
  {
    throw std::logic_error("Singleton " + std::to_string(id) +
                           " already exists");
  }
  sets[id] = new Singleton(id);
}

int UnionFind::Find(int id)
{
  if (sets.find(id) == sets.end())
  {
    MakeSet(id);
  }

  if (sets[id]->parent == id)
  {
    return id;
  }
  else
  {
    return sets[id]->parent = Find(sets[id]->parent);
  }
}

void UnionFind::Union(int x, int y)
{
  int xRoot = Find(x);
  int yRoot = Find(y);
  if (xRoot == yRoot)
  {
    return;
  }

  if (sets[xRoot]->rank < sets[yRoot]->rank ||
      (sets[xRoot]->rank < sets[yRoot]->rank && xRoot < yRoot))
  {
    sets[xRoot]->parent = yRoot;
    sets[yRoot]->rank = sets[yRoot]->rank + 1;
  }
  else
  {
    sets[yRoot]->parent = xRoot;
    sets[xRoot]->rank = sets[xRoot]->rank + 1;
  }
}
