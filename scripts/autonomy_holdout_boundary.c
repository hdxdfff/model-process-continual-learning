#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <linux/landlock.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

static const __u64 read_rights = LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR |
                                  LANDLOCK_ACCESS_FS_EXECUTE;
static const __u64 write_rights = LANDLOCK_ACCESS_FS_WRITE_FILE | LANDLOCK_ACCESS_FS_REMOVE_DIR |
                                   LANDLOCK_ACCESS_FS_REMOVE_FILE | LANDLOCK_ACCESS_FS_MAKE_REG |
                                   LANDLOCK_ACCESS_FS_MAKE_DIR | LANDLOCK_ACCESS_FS_REFER |
                                   LANDLOCK_ACCESS_FS_TRUNCATE;
static const __u64 deny_creation = LANDLOCK_ACCESS_FS_MAKE_SOCK | LANDLOCK_ACCESS_FS_MAKE_SYM |
                                     LANDLOCK_ACCESS_FS_MAKE_FIFO | LANDLOCK_ACCESS_FS_MAKE_BLOCK |
                                     LANDLOCK_ACCESS_FS_MAKE_CHAR;

static void fail(const char *label)
{
    perror(label);
    exit(74);
}

static void allow_path(int ruleset, const char *spec)
{
    if ((spec[0] != 'r' && spec[0] != 'w') || spec[1] != ':' || spec[2] != '/') {
        fprintf(stderr, "allow entries must be r:/absolute/path or w:/absolute/path\n");
        exit(64);
    }
    int entry = open(spec + 2, O_PATH | O_CLOEXEC);
    if (entry == -1)
        fail(spec);

    struct stat info;
    if (fstat(entry, &info) == -1)
        fail("fstat allowed path");

    __u64 rights = read_rights;
    if (spec[0] == 'w')
        rights |= write_rights;
    if (!S_ISDIR(info.st_mode))
        rights &= LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_EXECUTE |
                  LANDLOCK_ACCESS_FS_WRITE_FILE | LANDLOCK_ACCESS_FS_TRUNCATE;

    struct landlock_path_beneath_attr subtree = {
        .allowed_access = rights, .parent_fd = entry
    };
    if (syscall(SYS_landlock_add_rule, ruleset, LANDLOCK_RULE_PATH_BENEATH, &subtree, 0) == -1)
        fail("landlock_add_rule");
    close(entry);
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: %s r:/allowed/path [w:/output] -- /absolute/command ...\n", argv[0]);
        return 64;
    }
    int abi = syscall(SYS_landlock_create_ruleset, NULL, 0, LANDLOCK_CREATE_RULESET_VERSION);
    if (abi < 3) {
        fprintf(stderr, "holdout boundary requires Linux Landlock ABI 3 or later\n");
        return 78;
    }
    struct landlock_ruleset_attr policy = {
        .handled_access_fs = read_rights | write_rights | deny_creation
    };
    int ruleset = syscall(SYS_landlock_create_ruleset, &policy, sizeof(policy), 0);
    if (ruleset == -1)
        fail("landlock_create_ruleset");
    int command = 1;
    while (command < argc && strcmp(argv[command], "--") != 0)
        allow_path(ruleset, argv[command++]);
    if (++command >= argc || argv[command][0] != '/')
        return 64;

    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == -1)
        fail("PR_SET_NO_NEW_PRIVS");
    if (syscall(SYS_landlock_restrict_self, ruleset, 0) == -1)
        fail("landlock_restrict_self");
    close(ruleset);
    if (syscall(SYS_close_range, 3U, ~0U, 0) == -1)
        fail("close inherited file descriptors");
    execv(argv[command], argv + command);
    fail("execv");
}
