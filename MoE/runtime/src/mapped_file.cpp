#include "luonnotar/mapped_file.hpp"

#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace luonnotar {

MappedFile::~MappedFile() { close(); }

void MappedFile::close() {
#ifdef _WIN32
    if (data_) {
        UnmapViewOfFile(data_);
        data_ = nullptr;
    }
    if (map_handle_) { CloseHandle(map_handle_); map_handle_ = nullptr; }
    if (file_handle_) { CloseHandle(file_handle_); file_handle_ = nullptr; }
#else
    if (data_ && data_ != static_cast<const uint8_t*>(MAP_FAILED)) munmap(const_cast<uint8_t*>(data_), size_);
    data_ = nullptr;
    if (file_handle_ != nullptr && file_handle_ != reinterpret_cast<void*>(-1)) close((int)(intptr_t)file_handle_);
    file_handle_ = nullptr;
#endif
    size_ = 0;
}

bool MappedFile::open(const std::filesystem::path& path, std::string& err) {
    close();
#ifdef _WIN32
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) { err = "cannot open model file for mapping"; return false; }
    LARGE_INTEGER fs{};
    if (!GetFileSizeEx(file, &fs) || fs.QuadPart <= 0) { CloseHandle(file); err = "cannot size model file"; return false; }
    HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!map) { CloseHandle(file); err = "CreateFileMappingW failed"; return false; }
    void* view = MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
    if (!view) { CloseHandle(map); CloseHandle(file); err = "MapViewOfFile failed"; return false; }
    file_handle_ = file;
    map_handle_ = map;
    data_ = static_cast<const uint8_t*>(view);
    size_ = static_cast<size_t>(fs.QuadPart);
    return true;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open model file for mapping"; return false; }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); err = "cannot size model file"; return false; }
    void* p = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) { ::close(fd); err = "mmap failed"; return false; }
    file_handle_ = reinterpret_cast<void*>(static_cast<intptr_t>(fd));
    data_ = static_cast<const uint8_t*>(p);
    size_ = static_cast<size_t>(st.st_size);
    return true;
#endif
}

} // namespace luonnotar
