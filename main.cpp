#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <queue>
#include <cmath>
#include "raylib.h"

const int WALL = 0;
const int PATH = 1;
const int START = 2;
const int END = 3;

using Grid = std::vector<std::vector<int>>;
struct Pos
{
    int r, c;
};
struct Result
{
    bool found = false;
    int explored = 0;
    std::vector<Pos> path;
};

class Maze
{
public:
    Maze(int n) : n(n), grid(n, std::vector<int>(n, WALL)), rng(std::random_device{}()) {}
    void generate(double loopFraction = 0.0)
    {
        carve(1, 1);
        if (loopFraction > 0.0)
            addLoops(loopFraction); // braid: remove walls to create loops
        grid[1][1] = START;
        startPos = {1, 1};
        placeRandomEnd();
    }

    // Braiding: turn the perfect maze into one with cycles by removing some
    // interior walls. Each wall removed joins two already-connected corridors,
    // so it introduces a loop -> multiple routes exist between cells.
    void addLoops(double fraction)
    {
        std::uniform_real_distribution<double> prob(0.0, 1.0);
        for (int r = 1; r < n - 1; r++)
        {
            for (int c = 1; c < n - 1; c++)
            {
                if (grid[r][c] != WALL)
                    continue;
                bool horiz = (grid[r][c - 1] != WALL && grid[r][c + 1] != WALL &&
                              grid[r - 1][c] == WALL && grid[r + 1][c] == WALL);
                bool vert = (grid[r - 1][c] != WALL && grid[r + 1][c] != WALL &&
                             grid[r][c - 1] == WALL && grid[r][c + 1] == WALL);
                if ((horiz || vert) && prob(rng) < fraction)
                    grid[r][c] = PATH;
            }
        }
    }

    Result solveBFS()
    {
        std::vector<std::vector<bool>> seen(n, std::vector<bool>(n, false));
        std::vector<std::vector<Pos>> parent(n, std::vector<Pos>(n, {-1, -1}));
        std::queue<Pos> q;
        q.push(startPos);
        seen[startPos.r][startPos.c] = true;
        Result res;
        while (!q.empty())
        {
            Pos cur = q.front();
            q.pop();
            res.explored++;
            if (grid[cur.r][cur.c] == END)
            {
                res.found = true;
                res.path = rebuild(parent, cur);
                return res;
            }
            for (Pos nb : neighbours(cur))
                if (!seen[nb.r][nb.c])
                {
                    seen[nb.r][nb.c] = true;
                    parent[nb.r][nb.c] = cur;
                    q.push(nb);
                }
        }
        return res;
    }

    Result solveDFS()
    {
        std::vector<std::vector<bool>> seen(n, std::vector<bool>(n, false));
        std::vector<std::vector<Pos>> parent(n, std::vector<Pos>(n, {-1, -1}));
        std::vector<Pos> stk;
        stk.push_back(startPos);
        seen[startPos.r][startPos.c] = true;
        Result res;
        while (!stk.empty())
        {
            Pos cur = stk.back();
            stk.pop_back();
            res.explored++;
            if (grid[cur.r][cur.c] == END)
            {
                res.found = true;
                res.path = rebuild(parent, cur);
                return res;
            }
            for (Pos nb : neighbours(cur))
                if (!seen[nb.r][nb.c])
                {
                    seen[nb.r][nb.c] = true;
                    parent[nb.r][nb.c] = cur;
                    stk.push_back(nb);
                }
        }
        return res;
    }

    Result solveAStar()
    {
        const int INF = 1e9;
        std::vector<std::vector<int>> g(n, std::vector<int>(n, INF));
        std::vector<std::vector<Pos>> parent(n, std::vector<Pos>(n, {-1, -1}));
        std::vector<std::vector<bool>> done(n, std::vector<bool>(n, false));

        auto h = [&](Pos p)
        { return std::abs(p.r - endPos.r) + std::abs(p.c - endPos.c); };

        using Node = std::tuple<int, int, int, int, int>; // {f, h, g, r, c}
        std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;

        g[startPos.r][startPos.c] = 0;
        pq.push({h(startPos), h(startPos), 0, startPos.r, startPos.c});

        Result res;
        while (!pq.empty())
        {
            auto [f, hc, gc, r, c] = pq.top();
            pq.pop(); // hc = h (tie-break), gc = real g
            if (done[r][c])
                continue;
            done[r][c] = true;
            res.explored++;

            if (grid[r][c] == END)
            {
                res.found = true;
                res.path = rebuild(parent, {r, c});
                return res;
            }

            for (Pos nb : neighbours({r, c}))
            {
                int ng = gc + 1; // real path cost, not the heuristic
                if (ng < g[nb.r][nb.c])
                {
                    g[nb.r][nb.c] = ng;
                    parent[nb.r][nb.c] = {r, c};
                    pq.push({ng + h(nb), h(nb), ng, nb.r, nb.c}); // f, then h, then g
                }
            }
        }
        return res;
    }

    void drawVisuals(const std::vector<Pos> &path, int cellSize) const
    {
        for (int r = 0; r < n; r++)
            for (int c = 0; c < n; c++)
            {
                Color color = BLACK;
                if (grid[r][c] == PATH)
                    color = RAYWHITE;
                if (grid[r][c] == START)
                    color = GREEN;
                if (grid[r][c] == END)
                    color = RED;
                DrawRectangle(c * cellSize, r * cellSize, cellSize, cellSize, color);
            }
        for (Pos p : path)
            if (grid[p.r][p.c] != START && grid[p.r][p.c] != END)
                DrawRectangle(p.c * cellSize, p.r * cellSize, cellSize, cellSize, BLUE);
    }

private:
    int n;
    Grid grid;
    std::mt19937 rng;
    Pos startPos{1, 1}, endPos{1, 1};
    std::vector<Pos> neighbours(Pos p) const
    {
        std::vector<Pos> out;
        const int dr[4] = {-1, 1, 0, 0}, dc[4] = {0, 0, -1, 1};
        for (int i = 0; i < 4; i++)
        {
            int nr = p.r + dr[i], nc = p.c + dc[i];
            if (nr >= 0 && nr < n && nc >= 0 && nc < n && grid[nr][nc] != WALL)
                out.push_back({nr, nc});
        }
        return out;
    }
    std::vector<Pos> rebuild(const std::vector<std::vector<Pos>> &parent, Pos cur) const
    {
        std::vector<Pos> path;
        while (!(cur.r == -1))
        {
            path.push_back(cur);
            if (cur.r == startPos.r && cur.c == startPos.c)
                break;
            cur = parent[cur.r][cur.c];
        }
        std::reverse(path.begin(), path.end());
        return path;
    }
    void carve(int r, int c)
    {
        grid[r][c] = PATH;
        std::vector<std::pair<int, int>> dirs = {{-2, 0}, {2, 0}, {0, -2}, {0, 2}};
        std::shuffle(dirs.begin(), dirs.end(), rng);
        for (auto [dr, dc] : dirs)
        {
            int nr = r + dr, nc = c + dc;
            if (nr > 0 && nr < n - 1 && nc > 0 && nc < n - 1 && grid[nr][nc] == WALL)
            {
                grid[r + dr / 2][c + dc / 2] = PATH;
                carve(nr, nc);
            }
        }
    }
    void placeRandomEnd()
    {
        std::vector<Pos> rooms;
        for (int r = 1; r < n; r += 2)
            for (int c = 1; c < n; c += 2)
                if (!(r == 1 && c == 1) && grid[r][c] == PATH)
                    rooms.push_back({r, c});
        std::uniform_int_distribution<size_t> pick(0, rooms.size() - 1);
        endPos = rooms[pick(rng)];
        grid[endPos.r][endPos.c] = END;
    }
};

int main()
{
    int n = 41; //should always be odd!
    const double LOOP_FRACTION = 0.125; // 0.0 = original perfect maze; >0 braids in loops
    Maze maze(n);
    maze.generate(LOOP_FRACTION);
    Result bfs = maze.solveBFS(), dfs = maze.solveDFS(), astar = maze.solveAStar();
    std::cout << "Algorithm  | path length | cells explored\n";
    std::cout << "-----------+-------------+----------------\n";
    std::cout << "BFS        |      " << bfs.path.size() << "      |      " << bfs.explored << "\n";
    std::cout << "DFS        |      " << dfs.path.size() << "      |      " << dfs.explored << "\n";
    std::cout << "A*         |      " << astar.path.size() << "      |      " << astar.explored << "\n\n";

    int targetWindow = 780;
    int cellSize = targetWindow / n;
    if (cellSize < 4)
        cellSize = 4;
    int screenWidth = n * cellSize, screenHeight = n * cellSize;
    SetConfigFlags(FLAG_WINDOW_TOPMOST);
    InitWindow(screenWidth, screenHeight, "Maze Solver Visualizer");
    SetWindowPosition(80, 80);
    SetTargetFPS(60);
    int mode = 0;
    while (!WindowShouldClose())
    {
        if (IsKeyPressed(KEY_ONE))
            mode = 0;
        if (IsKeyPressed(KEY_TWO))
            mode = 1;
        if (IsKeyPressed(KEY_THREE))
            mode = 2;
        const std::vector<Pos> &shownPath = (mode == 0) ? bfs.path : (mode == 1) ? dfs.path
                                                                                 : astar.path;
        BeginDrawing();
        ClearBackground(BLACK);
        maze.drawVisuals(shownPath, cellSize);
        DrawText("1: BFS   2: DFS   3: A*", 8, 8, 20, YELLOW);
        EndDrawing();
    }
    CloseWindow();
    return 0;
}