#pragma once

#include <vector>
#include <queue>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <functional>

// ============================================================
// ThreadPool: 轻量线程池
// ============================================================
class ThreadPool {
public:
    explicit ThreadPool(size_t n) {
        for (size_t i = 0; i < n; ++i)
            workers_.emplace_back(&ThreadPool::loop, this);
    }
    ~ThreadPool() {
        stop_.store(true);
        cv_.notify_all();
        for (auto& w : workers_) if (w.joinable()) w.join();
    }

    void parallel_for(size_t total, size_t grain,
                      const std::function<void(size_t, size_t)>& fn) {
        if (total == 0) return;
        size_t n = std::min((total + grain - 1) / grain, workers_.size());
        if (n <= 1) { fn(0, total); return; }
        size_t chunk = (total + n - 1) / n;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (size_t i = 1; i < n; ++i) {
                size_t b = i * chunk, e = std::min(b + chunk, total);
                pending_.fetch_add(1);
                tasks_.push({[&fn, b, e]{ fn(b, e); }});
            }
        }
        cv_.notify_all();
        fn(0, std::min(chunk, total));
        if (pending_.load() > 0) {
            std::unique_lock<std::mutex> lk(mu_);
            done_.wait(lk, [this]{ return pending_.load() == 0; });
        }
    }

private:
    struct Task { std::function<void()> fn; };
    void loop() {
        while (true) {
            Task t;
            { std::unique_lock<std::mutex> lk(mu_);
              cv_.wait(lk, [this]{ return stop_.load() || !tasks_.empty(); });
              if (stop_.load() && tasks_.empty()) return;
              t = std::move(tasks_.front()); tasks_.pop(); }
            t.fn();
            if (pending_.fetch_sub(1) == 1) done_.notify_all();
        }
    }
    std::vector<std::thread> workers_;
    std::queue<Task> tasks_;
    std::mutex mu_;
    std::condition_variable cv_, done_;
    std::atomic<bool> stop_{false};
    std::atomic<int> pending_{0};
};
