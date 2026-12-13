# Local POSIX signal fixture. No user-supplied PID, path or executable.
use strict;
use warnings;
use POSIX qw(setsid WNOHANG);
use Time::HiRes qw(time sleep);
$| = 1;
die "no arguments" if @ARGV;
my $original = getpgrp();
pipe(my $reader, my $writer) or die "pipe";
my $leader = fork();
die "fork" unless defined $leader;
if (!$leader) {
    close $reader;
    alarm 18;
    die "private session" unless setsid() == $$ && getpgrp() == $$;
    $SIG{TERM} = 'IGNORE';
    my $worker = fork();
    die "worker" unless defined $worker;
    if (!$worker) {
        alarm 18;
        my $message = join(' ', $$, getpgrp())."\n";
        syswrite($writer, $message);
        close $writer;
        while (1) { sleep 0.2 }
    }
    close $writer;
    while (1) { sleep 0.2 }
}
close $writer;
alarm 20;
my ($worker,$pgid) = split ' ', scalar(<$reader>);
close $reader;
die "identity" unless defined $worker && $leader > 1 && $worker > 1 &&
    $worker != $leader && $leader == $pgid && $pgid != $original &&
    getpgrp($leader) == $leader && getpgrp($worker) == $leader;
print "READY $leader $worker $pgid $original\n";
my $reaped = 0;
while (my $line = <STDIN>) {
    $line =~ s/[\r\n]+$//;
    if ($line eq 'TERM' || $line eq 'KILL') {
        die "lost identity" if $reaped || getpgrp($leader) != $pgid || getpgrp() == $pgid;
        my $n = kill $line, -$pgid;
        print "SENT $n\n";
    } elsif ($line =~ /^WAIT ([15])$/) {
        my $until = time() + $1;
        while (time() < $until) {
            $reaped = 1 if !$reaped && waitpid($leader, WNOHANG) == $leader;
            last if $reaped && !kill(0, $worker);
            sleep 0.02;
        }
        if ($reaped && !kill(0, $worker)) {
            print "REAPED\n";
            exit 0;
        }
        print "LIVE\n";
    } else {
        last;
    }
}
if (!$reaped && getpgrp($leader) == $pgid && getpgrp() != $pgid) {
    kill 'KILL', -$pgid;
    waitpid($leader, 0);
}
exit 2;
